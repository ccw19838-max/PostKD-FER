"""RAF-DB dataset, stratified split, balancing, and paired mask transforms."""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


NUM_CLASSES = 7
EMOTION_NAMES = [
    'Surprise', 'Fear', 'Disgust', 'Happiness',
    'Sadness', 'Anger', 'Neutral',
]
MASK_IGNORE_INDEX = 255
MASK_CLASSES = 4


class MixtureClassSampler(Sampler):
    """Sample from a controlled mixture of natural and uniform class priors.

    ``mix_ratio=0`` is the original natural distribution and ``mix_ratio=1``
    is class-uniform.  Sampling remains replacement-based so every epoch has
    the same number of optimizer examples without fully flattening RAF-DB's
    long tail.
    """

    def __init__(self, labels, mix_ratio=0.25, generator=None):
        labels = torch.as_tensor(labels, dtype=torch.long)
        if labels.ndim != 1 or labels.numel() == 0:
            raise ValueError('labels must be a non-empty 1D sequence')
        if not 0.0 <= float(mix_ratio) <= 1.0:
            raise ValueError('mix_ratio must be in [0, 1]')
        self.labels = labels
        self.mix_ratio = float(mix_ratio)
        self.generator = generator
        counts = torch.bincount(labels, minlength=NUM_CLASSES).float()
        if torch.any(counts <= 0):
            raise ValueError('mixture sampling requires every class to exist')
        self.class_counts = counts
        natural = counts / counts.sum()
        uniform = torch.full_like(natural, 1.0 / NUM_CLASSES)
        self.target_class_probabilities = (
            (1.0 - self.mix_ratio) * natural + self.mix_ratio * uniform
        )
        # Each sample in a class gets equal mass; normalizing is unnecessary
        # for WeightedRandomSampler but retaining the values aids auditing.
        self.sample_weights = (
            self.target_class_probabilities / natural
        )[labels]

    def __iter__(self):
        indices = torch.multinomial(
            self.sample_weights,
            num_samples=len(self.labels),
            replacement=True,
            generator=self.generator,
        )
        return iter(indices.tolist())

    def __len__(self):
        return len(self.labels)

    def manifest(self):
        return {
            'method': 'mixture_sampler',
            'mix_ratio': self.mix_ratio,
            'natural_class_probabilities': (
                (self.class_counts / self.class_counts.sum()).tolist()
            ),
            'target_class_probabilities': (
                self.target_class_probabilities.tolist()
            ),
        }


class ClassAwareBatchSampler(Sampler):
    """Yield batches with explicit Fear/Disgust quotas.

    Quotas are enforced without duplicate indices inside a batch. Samples may
    be reused in later batches, which is necessary for the small Fear class.
    The remaining slots are drawn using the natural class prior, so this does
    not turn the entire epoch into a uniform sampler.
    """

    def __init__(self, labels, batch_size=64, fear_quota=2,
                 disgust_quota=4, generator=None, drop_last=True):
        labels = torch.as_tensor(labels, dtype=torch.long)
        if labels.ndim != 1 or labels.numel() == 0:
            raise ValueError('labels must be a non-empty 1D sequence')
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        if fear_quota < 0 or disgust_quota < 0:
            raise ValueError('class quotas must be non-negative')
        if fear_quota + disgust_quota > batch_size:
            raise ValueError('Fear/Disgust quotas exceed batch size')
        self.labels = labels
        self.batch_size = int(batch_size)
        self.fear_quota = int(fear_quota)
        self.disgust_quota = int(disgust_quota)
        self.generator = generator
        self.drop_last = bool(drop_last)
        self.class_counts = torch.bincount(labels, minlength=NUM_CLASSES)
        if self.class_counts[1] == 0 or self.class_counts[2] == 0:
            raise ValueError('class-aware sampling requires Fear and Disgust')
        if self.class_counts[1] < fear_quota or self.class_counts[2] < disgust_quota:
            raise ValueError(
                'class-aware quota exceeds the number of unique class samples'
            )
        natural = self.class_counts.float() / labels.numel()
        self.natural_class_probabilities = natural
        self._class_pools = {
            index: torch.where(labels == index)[0]
            for index in range(NUM_CLASSES)
        }

    def __len__(self):
        if self.drop_last:
            return len(self.labels) // self.batch_size
        return math.ceil(len(self.labels) / self.batch_size)

    def _draw_from_class(self, class_index, count, used):
        pool = self._class_pools[class_index]
        if count == 0:
            return []
        available = pool[~torch.isin(pool, used)]
        if available.numel() < count:
            raise RuntimeError('not enough unique class samples for a batch')
        source = available
        order = torch.randperm(source.numel(), generator=self.generator)
        return source[order[:count]].tolist()

    def __iter__(self):
        for _batch_index in range(len(self)):
            selected = []
            used = torch.empty(0, dtype=torch.long)
            fear = self._draw_from_class(1, self.fear_quota, used)
            selected.extend(fear)
            used = torch.as_tensor(selected, dtype=torch.long)
            disgust = self._draw_from_class(2, self.disgust_quota, used)
            selected.extend(disgust)
            used = torch.as_tensor(selected, dtype=torch.long)
            remaining_count = self.batch_size - len(selected)
            if not self.drop_last and _batch_index == len(self) - 1:
                remaining_count = min(
                    remaining_count, len(self.labels) - _batch_index * self.batch_size
                )
            if remaining_count > 0:
                all_indices = torch.arange(len(self.labels))
                available = all_indices[~torch.isin(all_indices, used)]
                # Uniform sampling over examples reproduces the natural class
                # distribution because class frequency is encoded by pool size.
                weights = torch.ones(available.numel(), dtype=torch.float32)
                if available.numel() < remaining_count:
                    raise RuntimeError('not enough unique samples for a batch')
                extra = torch.multinomial(
                    weights, remaining_count, replacement=False,
                    generator=self.generator,
                )
                selected.extend(available[extra].tolist())
            order = torch.randperm(len(selected), generator=self.generator)
            yield [selected[index] for index in order.tolist()]

    def manifest(self):
        return {
            'method': 'class_aware_batch',
            'batch_size': self.batch_size,
            'fear_quota': self.fear_quota,
            'disgust_quota': self.disgust_quota,
            'natural_class_probabilities': self.natural_class_probabilities.tolist(),
            'no_duplicate_within_batch': True,
        }


class PairedRandAugment:
    """RandAugment subset whose geometric operations also transform masks."""

    def __init__(self, num_ops=2, magnitude=9):
        self.num_ops = int(num_ops)
        self.magnitude = int(magnitude)

    def __call__(self, image, mask):
        operations = (
            'identity', 'shear_x', 'shear_y', 'translate_x', 'translate_y',
            'rotate', 'brightness', 'saturation', 'contrast', 'sharpness',
            'posterize', 'solarize', 'autocontrast', 'equalize', 'invert',
        )
        level = min(max(self.magnitude, 0), 30) / 30.0
        for _ in range(self.num_ops):
            operation = operations[int(torch.randint(len(operations), (1,)))]
            signed = -1.0 if bool(torch.randint(2, (1,))) else 1.0
            if operation == 'shear_x':
                angle = math.degrees(math.atan(signed * 0.3 * level))
                image = TF.affine(image, 0.0, [0, 0], 1.0, [angle, 0.0])
                mask = TF.affine(
                    mask, 0.0, [0, 0], 1.0, [angle, 0.0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=MASK_IGNORE_INDEX,
                )
            elif operation == 'shear_y':
                angle = math.degrees(math.atan(signed * 0.3 * level))
                image = TF.affine(image, 0.0, [0, 0], 1.0, [0.0, angle])
                mask = TF.affine(
                    mask, 0.0, [0, 0], 1.0, [0.0, angle],
                    interpolation=InterpolationMode.NEAREST,
                    fill=MASK_IGNORE_INDEX,
                )
            elif operation in {'translate_x', 'translate_y'}:
                distance = int(round(0.45 * level * (
                    image.width if operation == 'translate_x'
                    else image.height
                )))
                translation = (
                    [int(signed * distance), 0]
                    if operation == 'translate_x'
                    else [0, int(signed * distance)]
                )
                image = TF.affine(image, 0.0, translation, 1.0, [0.0, 0.0])
                mask = TF.affine(
                    mask, 0.0, translation, 1.0, [0.0, 0.0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=MASK_IGNORE_INDEX,
                )
            elif operation == 'rotate':
                angle = signed * 30.0 * level
                image = TF.rotate(image, angle)
                mask = TF.rotate(
                    mask, angle, interpolation=InterpolationMode.NEAREST,
                    fill=MASK_IGNORE_INDEX,
                )
            elif operation == 'brightness':
                image = TF.adjust_brightness(image, 1.0 + signed * 0.9 * level)
            elif operation == 'saturation':
                image = TF.adjust_saturation(image, 1.0 + signed * 0.9 * level)
            elif operation == 'contrast':
                image = TF.adjust_contrast(image, 1.0 + signed * 0.9 * level)
            elif operation == 'sharpness':
                image = TF.adjust_sharpness(image, 1.0 + signed * 0.9 * level)
            elif operation == 'posterize':
                image = TF.posterize(image, max(1, 8 - int(round(4 * level))))
            elif operation == 'solarize':
                image = TF.solarize(image, 255.0 * (1.0 - level))
            elif operation == 'autocontrast':
                image = TF.autocontrast(image)
            elif operation == 'equalize':
                image = TF.equalize(image)
            elif operation == 'invert':
                image = TF.invert(image)
        return image, mask


class PairedRAFDBTransform:
    """Apply stochastic geometry identically to an image and semantic mask."""

    def __init__(self, phase='train', strong=False, use_randaug=False,
                 randaugment_n=2, randaugment_m=9,
                 random_erasing_prob=None):
        self.phase = phase
        self.strong = strong
        self.randaugment = (
            PairedRandAugment(randaugment_n, max(randaugment_m, 12)
                              if strong else randaugment_m)
            if phase == 'train' and use_randaug else None
        )
        self.color_jitter = transforms.ColorJitter(
            brightness=0.5 if strong else 0.4,
            contrast=0.5 if strong else 0.4,
            saturation=0.4 if strong else 0.3,
            hue=0.15 if strong else 0.1,
        )
        if random_erasing_prob is None:
            random_erasing_prob = 0.3 if strong else 0.2
        self.random_erasing_prob = (
            float(random_erasing_prob) if phase == 'train' else 0.0
        )

    @staticmethod
    def _random_erasing(image, mask):
        height, width = image.shape[-2:]
        area = height * width
        for _ in range(10):
            erase_area = area * float(torch.empty(1).uniform_(0.02, 0.33))
            aspect = float(torch.empty(1).uniform_(0.3, 1 / 0.3))
            erase_h = int(round(math.sqrt(erase_area * aspect)))
            erase_w = int(round(math.sqrt(erase_area / aspect)))
            if 0 < erase_h < height and 0 < erase_w < width:
                top = int(torch.randint(0, height - erase_h + 1, (1,)))
                left = int(torch.randint(0, width - erase_w + 1, (1,)))
                image[:, top:top + erase_h, left:left + erase_w] = 0.0
                mask[top:top + erase_h, left:left + erase_w] = MASK_IGNORE_INDEX
                break
        return image, mask


    def __call__(self, image, mask):
        image = TF.resize(image, [224, 224], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [224, 224], interpolation=InterpolationMode.NEAREST)
        if self.phase == 'train':
            if bool(torch.rand(()) < 0.5):
                image, mask = TF.hflip(image), TF.hflip(mask)
            image = self.color_jitter(image)
            rotation = 25.0 if self.strong else 15.0
            angle = float(torch.empty(1).uniform_(-rotation, rotation))
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST,
                             fill=MASK_IGNORE_INDEX)
            if self.strong:
                max_x = int(round(0.15 * image.width))
                max_y = int(round(0.15 * image.height))
                translate = [
                    int(torch.randint(-max_x, max_x + 1, (1,))),
                    int(torch.randint(-max_y, max_y + 1, (1,))),
                ]
                scale = float(torch.empty(1).uniform_(0.9, 1.1))
                image = TF.affine(image, 0.0, translate, scale, [0.0, 0.0])
                mask = TF.affine(mask, 0.0, translate, scale, [0.0, 0.0],
                                 interpolation=InterpolationMode.NEAREST,
                                 fill=MASK_IGNORE_INDEX)
            if self.randaugment is not None:
                image, mask = self.randaugment(image, mask)
        image = TF.normalize(TF.to_tensor(image),
                             mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
        mask = torch.as_tensor(np.array(mask, dtype=np.uint8), dtype=torch.long)
        if (self.phase == 'train' and self.random_erasing_prob > 0
                and bool(torch.rand(()) < self.random_erasing_prob)):
            image, mask = self._random_erasing(image, mask)
        return image, mask


class MinorityRAFDBTransform(PairedRAFDBTransform):
    """Conservative paired augmentation for Fear and Disgust.

    The stronger legacy transform is useful for broad minority oversampling,
    but its large rotations/erasing can remove the very mouth and eye cues
    needed by these two classes. This transform keeps geometry within the
    ranges used by the dedicated long-tail experiments.
    """

    def __init__(self, phase='train', random_erasing_prob=0.0):
        super().__init__(
            phase=phase, strong=False, use_randaug=False,
            random_erasing_prob=random_erasing_prob,
        )
        self.color_jitter = transforms.ColorJitter(
            brightness=0.10, contrast=0.10, saturation=0.05, hue=0.02,
        )

    def __call__(self, image, mask=None):
        image = TF.resize(
            image, [224, 224], interpolation=InterpolationMode.BILINEAR
        )
        if mask is not None:
            mask = TF.resize(
                mask, [224, 224], interpolation=InterpolationMode.NEAREST
            )
        if self.phase == 'train':
            if bool(torch.rand(()) < 0.5):
                image = TF.hflip(image)
                if mask is not None:
                    mask = TF.hflip(mask)
            image = self.color_jitter(image)
            angle = float(torch.empty(1).uniform_(-8.0, 8.0))
            image = TF.rotate(image, angle)
            if mask is not None:
                mask = TF.rotate(
                    mask, angle, interpolation=InterpolationMode.NEAREST,
                    fill=MASK_IGNORE_INDEX,
                )
            max_x = int(round(0.05 * image.width))
            max_y = int(round(0.05 * image.height))
            translate = [
                int(torch.randint(-max_x, max_x + 1, (1,))),
                int(torch.randint(-max_y, max_y + 1, (1,))),
            ]
            image = TF.affine(image, 0.0, translate, 1.0, [0.0, 0.0])
            if mask is not None:
                mask = TF.affine(
                    mask, 0.0, translate, 1.0, [0.0, 0.0],
                    interpolation=InterpolationMode.NEAREST,
                    fill=MASK_IGNORE_INDEX,
                )
        image = TF.normalize(
            TF.to_tensor(image),
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        if mask is None:
            return image
        mask = torch.as_tensor(np.array(mask, dtype=np.uint8), dtype=torch.long)
        return image, mask

def validate_mask_cache(mask_cache_dir, samples):
    cache_dir = Path(mask_cache_dir)
    manifest_path = cache_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'semantic mask manifest missing: {manifest_path}')
    with manifest_path.open('r', encoding='utf-8') as handle:
        manifest = json.load(handle)
    if manifest.get('official_test_processed') is not False:
        raise RuntimeError('mask manifest must declare official_test_processed=false')
    if manifest.get('source_prefix') != 'train_':
        raise RuntimeError('mask manifest was not generated from train_* only')
    if manifest.get('output_size') != 224:
        raise RuntimeError('semantic mask cache must contain 224x224 masks')
    if manifest.get('ignore_index') != MASK_IGNORE_INDEX:
        raise RuntimeError('semantic mask cache uses an incompatible ignore index')
    masks_dir = cache_dir / 'masks'
    missing = [
        str(masks_dir / f'{Path(image_path).stem}.png')
        for image_path, _label in samples
        if not (masks_dir / f'{Path(image_path).stem}.png').is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f'semantic mask cache is incomplete; missing {len(missing)} masks, '
            f'first={missing[0]}'
        )
    return cache_dir, manifest


def _seed_worker(_worker_id):
    """Seed external augmentation RNGs from the PyTorch worker seed."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class RAFDBBalancedDataset(Dataset):
    """RAF-DB dataset with a deterministic stratified train/validation split."""

    def __init__(self, root_dir, phase='train', transform=None,
                 minority_transform=None, balance_method='none',
                 adaptive_augment=True, val_ratio=0.15, split_seed=42,
                 mask_cache_dir=None, minority_classes=None,
                 split_manifest=None, split_manifest_sha256=None):
        if phase not in {'train', 'val', 'test'}:
            raise ValueError("phase must be one of: train, val, test")
        if not 0.0 <= val_ratio < 1.0:
            raise ValueError("val_ratio must be in [0, 1)")
        if phase == 'val' and val_ratio == 0:
            raise ValueError("val_ratio must be greater than 0 for validation")

        self.root_dir = Path(root_dir)
        self.phase = phase
        self.transform = transform
        self.minority_transform = minority_transform
        self.balance_method = balance_method
        self.adaptive_augment = adaptive_augment
        self.val_ratio = val_ratio
        self.split_seed = split_seed
        self.mask_cache_dir = None
        self.mask_manifest = None
        self.split_manifest_path = (
            Path(split_manifest).resolve() if split_manifest else None
        )
        self.split_manifest_sha256 = None

        self.image_dir = self.root_dir / 'Image' / 'aligned'
        label_file = self.root_dir / 'EmoLabel' / 'list_patition_label.txt'
        if not label_file.exists():
            raise FileNotFoundError(f"label file not found: {label_file}")

        if self.split_manifest_path is not None:
            if phase == 'test':
                raise RuntimeError(
                    'submission split manifests never authorize official test access'
                )
            source_samples = self._read_manifest_samples(
                self.split_manifest_path, phase, split_manifest_sha256
            )
        else:
            source_prefix = 'test_' if phase == 'test' else 'train_'
            source_samples = self._read_samples(label_file, source_prefix)
            if phase in {'train', 'val'} and val_ratio > 0:
                source_samples = self._stratified_subset(source_samples)

        self.samples = source_samples
        if not self.samples:
            raise ValueError(f"no samples found for phase={phase}")
        if mask_cache_dir is not None and phase in {'train', 'val'}:
            self.mask_cache_dir, self.mask_manifest = validate_mask_cache(
                mask_cache_dir, self.samples
            )

        self.class_to_indices = {i: [] for i in range(NUM_CLASSES)}
        for idx, (_, label) in enumerate(self.samples):
            self.class_to_indices[label].append(idx)
        self.class_counts = np.array(
            [len(self.class_to_indices[i]) for i in range(NUM_CLASSES)],
            dtype=np.int64,
        )
        nonzero_counts = self.class_counts[self.class_counts > 0]
        minority_threshold = nonzero_counts.mean()
        self.minority_classes = (
            set(int(item) for item in minority_classes)
            if minority_classes is not None else set(
                np.where((self.class_counts > 0) &
                         (self.class_counts < minority_threshold))[0].tolist()
            )
        )

        if phase == 'train' and balance_method == 'oversample':
            self._create_balanced_indices()

        self._print_statistics()

    def _read_samples(self, label_file, source_prefix):
        samples = []
        seen = set()
        with label_file.open('r', encoding='utf-8') as handle:
            for line_number, line in enumerate(handle, 1):
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) != 2:
                    raise ValueError(f'malformed RAF label row {line_number}')
                img_name, raw_label = parts
                if Path(img_name).name != img_name or not img_name.endswith('.jpg'):
                    raise ValueError(f'invalid RAF image name: {img_name}')
                if img_name in seen:
                    raise ValueError(f'duplicate RAF label entry: {img_name}')
                seen.add(img_name)
                if not img_name.startswith(('train_', 'test_')):
                    raise ValueError(f'unknown RAF partition: {img_name}')
                if not img_name.startswith(source_prefix):
                    continue
                label = int(raw_label) - 1
                if not 0 <= label < NUM_CLASSES:
                    raise ValueError(f"invalid label {raw_label} for {img_name}")
                img_path = self.image_dir / img_name.replace('.jpg', '_aligned.jpg')
                if not img_path.is_file():
                    raise FileNotFoundError(
                        f'RAF image missing; refusing a reduced dataset: {img_path}'
                    )
                samples.append((str(img_path), label))
        return samples

    def _read_manifest_samples(self, manifest_path, phase, expected_sha256):
        if not manifest_path.is_file():
            raise FileNotFoundError(f'split manifest missing: {manifest_path}')
        payload = manifest_path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if not expected_sha256:
            raise ValueError(
                'split_manifest_sha256 is required with split_manifest'
            )
        if digest.lower() != str(expected_sha256).lower():
            raise RuntimeError(
                f'split manifest SHA-256 mismatch: expected={expected_sha256}, '
                f'actual={digest}'
            )
        manifest = json.loads(payload.decode('utf-8'))
        if manifest.get('schema') != 'saber-fer.raf-split.v1':
            raise RuntimeError('unsupported RAF split manifest schema')
        if 'test' in manifest.get('splits', {}):
            raise RuntimeError('submission split manifest must not contain test')
        entries = manifest.get('splits', {}).get(phase)
        if not isinstance(entries, list) or not entries:
            raise RuntimeError(f'split manifest has no {phase} samples')
        samples = []
        seen = set()
        official_labels = dict(self._read_samples(
            self.root_dir / 'EmoLabel' / 'list_patition_label.txt', 'train_'
        ))
        official_labels = {
            str(Path(path).resolve()): label for path, label in official_labels.items()
        }
        for entry in entries:
            relative_path = Path(entry['path'])
            if relative_path.is_absolute() or '..' in relative_path.parts:
                raise RuntimeError(f'invalid manifest path: {relative_path}')
            label = int(entry['label'])
            if not 0 <= label < NUM_CLASSES:
                raise RuntimeError(f'invalid manifest label: {label}')
            image_path = (self.root_dir / relative_path).resolve()
            try:
                image_path.relative_to(self.root_dir.resolve())
            except ValueError as exc:
                raise RuntimeError(
                    f'manifest path escapes RAF root: {relative_path}'
                ) from exc
            if not image_path.is_file():
                raise FileNotFoundError(f'manifest image missing: {image_path}')
            identity = str(image_path)
            if identity not in official_labels:
                raise RuntimeError(
                    f'manifest sample is not an official training image: {relative_path}'
                )
            if official_labels[identity] != label:
                raise RuntimeError(f'manifest label differs from official label: {relative_path}')
            if identity in seen:
                raise RuntimeError(f'duplicate manifest sample: {identity}')
            seen.add(identity)
            samples.append((str(image_path), label))
        other_phase = 'val' if phase == 'train' else 'train'
        other_paths = {
            str((self.root_dir / entry['path']).resolve())
            for entry in manifest.get('splits', {}).get(other_phase, [])
        }
        overlap = seen.intersection(other_paths)
        if overlap:
            raise RuntimeError(
                f'train/val manifest overlap: {next(iter(overlap))}'
            )
        expected_count = manifest.get('counts', {}).get(phase)
        if expected_count is not None and int(expected_count) != len(samples):
            raise RuntimeError(
                f'{phase} manifest count mismatch: '
                f'{len(samples)} != {expected_count}'
            )
        self.split_manifest_sha256 = digest
        return samples

    def _stratified_subset(self, samples):
        """Return the train or validation portion using one split definition."""
        rng = np.random.default_rng(self.split_seed)
        selected = []
        for class_idx in range(NUM_CLASSES):
            class_samples = [sample for sample in samples if sample[1] == class_idx]
            order = rng.permutation(len(class_samples))
            val_count = max(1, int(round(len(class_samples) * self.val_ratio)))
            val_positions = set(order[:val_count].tolist())
            for position, sample in enumerate(class_samples):
                is_validation = position in val_positions
                if (self.phase == 'val') == is_validation:
                    selected.append(sample)
        return selected

    def _create_balanced_indices(self):
        """Create progressively balanced indices without full equalization."""
        max_samples = int(self.class_counts.max())
        rng = np.random.default_rng(self.split_seed)
        self.balanced_indices = []

        print(f"\n{'=' * 70}")
        print("[balance] progressive oversampling")
        print(f"{'=' * 70}")

        for class_idx in range(NUM_CLASSES):
            class_samples = self.class_to_indices[class_idx]
            n_samples = len(class_samples)
            if n_samples == 0:
                raise ValueError(f"class {class_idx} is empty after splitting")

            ratio = n_samples / max_samples
            if ratio < 0.1:
                target_ratio = 0.5
            elif ratio < 0.2:
                target_ratio = 0.7
            elif ratio < 0.4:
                target_ratio = 0.85
            else:
                target_ratio = 1.0

            repeat_times = max(1.0, target_ratio * max_samples / n_samples)
            full_repeats = int(repeat_times)
            self.balanced_indices.extend(class_samples * full_repeats)

            remainder = repeat_times - full_repeats
            if remainder > 0:
                extra_count = int(n_samples * remainder)
                extras = rng.choice(class_samples, extra_count, replace=True)
                self.balanced_indices.extend(extras.tolist())

            balanced_count = int(n_samples * repeat_times)
            print(
                f"  class {class_idx}: {n_samples:>4} -> "
                f"{balanced_count:>4} (x{repeat_times:.1f})"
            )

        rng.shuffle(self.balanced_indices)
        print(f"  original samples: {len(self.samples)}")
        print(f"  balanced samples: {len(self.balanced_indices)}")
        print(f"{'=' * 70}\n")

    def _print_statistics(self):
        total = len(self.samples)
        print(f"\n{'=' * 70}")
        print(f"[dataset] {self.phase.upper()} ({total} samples)")
        print(f"{'=' * 70}")
        for index, (name, count) in enumerate(zip(EMOTION_NAMES, self.class_counts)):
            percentage = count / total * 100
            print(f"  {index}: {name:<10} {count:>5} ({percentage:>5.1f}%)")
        print(f"{'=' * 70}\n")

    def get_sampler_weights(self):
        if np.any(self.class_counts == 0):
            raise ValueError("weighted sampling requires every class to be present")
        class_weights = 1.0 / torch.as_tensor(self.class_counts, dtype=torch.float)
        return torch.as_tensor(
            [class_weights[label] for _, label in self.samples],
            dtype=torch.float,
        )

    def __len__(self):
        if hasattr(self, 'balanced_indices'):
            return len(self.balanced_indices)
        return len(self.samples)

    def __getitem__(self, idx):
        if hasattr(self, 'balanced_indices'):
            idx = self.balanced_indices[idx]

        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        use_minority_transform = (
            self.phase == 'train'
            and self.adaptive_augment
            and label in self.minority_classes
            and self.minority_transform is not None
        )
        transform = self.minority_transform if use_minority_transform else self.transform
        if self.mask_cache_dir is None:
            if transform is not None:
                image = transform(image)
            return image, label

        mask_path = self.mask_cache_dir / 'masks' / f'{Path(img_path).stem}.png'
        mask = Image.open(mask_path).convert('L')
        if mask.size != (224, 224):
            raise RuntimeError(f'invalid semantic mask size at {mask_path}')
        values = set(np.unique(np.asarray(mask, dtype=np.uint8)).tolist())
        if not values.issubset({0, 1, 2, 3, MASK_IGNORE_INDEX}):
            raise RuntimeError(f'invalid semantic mask classes at {mask_path}')
        if transform is not None:
            image, mask = transform(image, mask)
        else:
            image = TF.to_tensor(image)
            mask = torch.as_tensor(np.array(mask), dtype=torch.long)
        return image, label, mask


def get_adaptive_transforms(phase='train', strong=False, use_randaug=False,
                            randaugment_n=2, randaugment_m=9,
                            random_erasing_prob=None):
    """Build either the regular or stronger minority-class transform."""
    if phase == 'train':
        transform_list = [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
        ]
        if strong:
            transform_list.extend([
                transforms.ColorJitter(
                    brightness=0.5, contrast=0.5, saturation=0.4, hue=0.15,
                ),
                transforms.RandomRotation(25),
                transforms.RandomAffine(
                    degrees=0, translate=(0.15, 0.15), scale=(0.9, 1.1),
                ),
            ])
        else:
            transform_list.extend([
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1,
                ),
                transforms.RandomRotation(15),
            ])

        if use_randaug:
            try:
                from torchvision.transforms import RandAugment
                magnitude = max(randaugment_m, 12) if strong else randaugment_m
                transform_list.append(
                    RandAugment(num_ops=randaugment_n, magnitude=magnitude)
                )
            except ImportError:
                pass

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        erasing_prob = random_erasing_prob
        if erasing_prob is None:
            erasing_prob = 0.3 if strong else 0.2
        if erasing_prob > 0:
            transform_list.append(transforms.RandomErasing(p=erasing_prob))
    else:
        transform_list = [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    return transforms.Compose(transform_list)


def get_balanced_dataloader(root_dir, phase='train', batch_size=64,
                            num_workers=4, balance_method='none',
                            use_randaug=False, randaugment_n=2,
                            randaugment_m=9, random_erasing_prob=None,
                            adaptive_augment=True, val_ratio=0.15,
                            split_seed=42, mask_cache_dir=None,
                            balance_mix_ratio=0.25,
                            minority_augmentation=False,
                            class_aware_fear_quota=2,
                            class_aware_disgust_quota=4,
                            split_manifest=None,
                            split_manifest_sha256=None):
    """Create a reproducible train, validation, or official test loader."""
    transform_factory = (
        lambda strong: PairedRAFDBTransform(
            phase=phase,
            strong=strong,
            use_randaug=use_randaug,
            randaugment_n=randaugment_n,
            randaugment_m=randaugment_m,
            random_erasing_prob=random_erasing_prob,
        )
        if mask_cache_dir is not None and phase in {'train', 'val'}
        else get_adaptive_transforms(
            phase,
            strong=strong,
            use_randaug=use_randaug,
            randaugment_n=randaugment_n,
            randaugment_m=randaugment_m,
            random_erasing_prob=random_erasing_prob,
        )
    )
    transform = transform_factory(False)
    minority_transform = None
    minority_classes = None
    if phase == 'train' and adaptive_augment:
        if minority_augmentation:
            minority_transform = MinorityRAFDBTransform(phase='train')
            minority_classes = (1, 2)
        else:
            minority_transform = transform_factory(True)

    dataset_balance = balance_method if phase == 'train' else 'none'
    dataset = RAFDBBalancedDataset(
        root_dir,
        phase=phase,
        transform=transform,
        minority_transform=minority_transform,
        balance_method=dataset_balance,
        adaptive_augment=adaptive_augment,
        val_ratio=val_ratio,
        split_seed=split_seed,
        mask_cache_dir=mask_cache_dir,
        minority_classes=minority_classes,
        split_manifest=split_manifest,
        split_manifest_sha256=split_manifest_sha256,
    )

    generator = torch.Generator()
    generator.manual_seed(split_seed)
    loader_kwargs = {
        'num_workers': num_workers,
        'pin_memory': torch.cuda.is_available(),
        'worker_init_fn': _seed_worker,
        'generator': generator,
    }
    if phase == 'train' and balance_method == 'class_aware_batch':
        batch_sampler = ClassAwareBatchSampler(
            [label for _path, label in dataset.samples],
            batch_size=batch_size,
            fear_quota=class_aware_fear_quota,
            disgust_quota=class_aware_disgust_quota,
            generator=generator,
            drop_last=True,
        )
        dataset.sampler_manifest = batch_sampler.manifest()
        loader_kwargs['batch_sampler'] = batch_sampler
    elif phase == 'train' and balance_method == 'weighted_sampler':
        loader_kwargs['batch_size'] = batch_size
        loader_kwargs['drop_last'] = True
        loader_kwargs['sampler'] = WeightedRandomSampler(
            dataset.get_sampler_weights(),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
    elif phase == 'train' and balance_method == 'mixture_sampler':
        loader_kwargs['batch_size'] = batch_size
        loader_kwargs['drop_last'] = True
        sampler = MixtureClassSampler(
            [label for _path, label in dataset.samples],
            mix_ratio=balance_mix_ratio,
            generator=generator,
        )
        dataset.sampler_manifest = sampler.manifest()
        loader_kwargs['sampler'] = sampler
    else:
        loader_kwargs['batch_size'] = batch_size
        loader_kwargs['drop_last'] = phase == 'train'
        loader_kwargs['shuffle'] = phase == 'train'

    loader = DataLoader(dataset, **loader_kwargs)
    if len(loader) == 0:
        raise ValueError('data loader has no batches; reduce batch size or check the dataset')
    return loader, dataset


if __name__ == '__main__':
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'RAF-DB'
    for split in ('train', 'val', 'test'):
        loader, dataset = get_balanced_dataloader(
            data_dir,
            phase=split,
            batch_size=32,
            balance_method='none',
        )
        print(f"{split}: {len(dataset)} samples, {len(loader)} batches")
