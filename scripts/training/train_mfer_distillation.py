"""Knowledge distillation for MFER students with internal student validation.

The frozen teacher is always a POSTER V2 network; self-distillation from
previous MFER runs is no longer supported.
Public teacher checkpoints may have seen the student's validation images;
the teacher's training and selection provenance must be disclosed separately.
"""

import argparse
import csv
import io
import json
import math
import pickle
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.optim.swa_utils import AveragedModel, update_bn
from torchvision import transforms

from ..data.dataset_rafdb_balanced import get_balanced_dataloader
from ..external_emotion_dataset import AFFECTNET_TO_PROJECT
from .train_mfer_optimized import (
    ExperimentLogger,
    FocalLoss,
    LDAMLoss,
    LogitAdjustedCrossEntropy,
    ModelEMA,
    _apply_mixed_criterion,
    build_optimizer,
    build_scheduler,
    configure_cuda_memory_limit,
    configure_backbone_for_epoch,
    configure_mask_for_evaluation,
    configure_mask_for_training,
    clip_model_gradients,
    create_model_from_config,
    create_grad_scaler,
    cutmix_data,
    evaluate,
    evaluate_training_health,
    load_checkpoint,
    metrics_to_json,
    mixup_data,
    rand_bbox,
    parse_mask_region_dims,
    progressive_mixcut_schedule,
    save_checkpoint_atomic,
    save_semantic_mask_audit,
    save_state_dict_only,
    run_with_training_status,
    write_training_status,
    file_sha256,
    record_raf_partition,
    seed_everything,
    set_warmup_lr,
    step_epoch_scheduler,
    SEMANTIC_MASK_MODES,
    warm_start_semantic_v4,
)
from .semantic_mask_utils import (
    minority_boundary_loss,
    semantic_objective,
    semantic_targets_from_labels,
    unpack_batch,
    valence_training_schedule,
)
from .balanced_kd_losses import (
    bounded_target_kd_per_sample,
    dkd_components_per_sample,
    refined_kd_per_sample,
)
from .balanced_selection import (
    head_retention_eligible,
    selection_reference_from_history,
)
from .spatial_kd_integration import (
    spatial_gradient_diagnostic,
    spatial_kd_coefficient,
    spatial_kd_forward_pair,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def strip_module_prefix(state_dict):
    return {
        key[7:] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }


def checkpoint_state(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint
    return checkpoint.get(
        'model_state_dict',
        checkpoint.get('state_dict', checkpoint),
    )


class _PosterRecorderStub:
    """Placeholder for the recorder objects pickled into official POSTER
    V2 checkpoints by their training script."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {})


class _PosterCheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name in ('RecorderMeter', 'RecorderMeter1'):
            return _PosterRecorderStub
        return super().find_class(module, name)


class _PosterPickleModule:
    Unpickler = _PosterCheckpointUnpickler
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)


def load_poster_checkpoint(path, device):
    """Load a POSTER V2 checkpoint, tolerating its pickled recorder."""
    try:
        return load_checkpoint(path, device)
    except AttributeError:
        with Path(path).open('rb') as handle:
            buffer = io.BytesIO(handle.read())
        try:
            return torch.load(
                buffer,
                map_location=device,
                weights_only=False,
                pickle_module=_PosterPickleModule,
            )
        except TypeError:
            buffer.seek(0)
            return torch.load(
                buffer,
                map_location=device,
                pickle_module=_PosterPickleModule,
            )


def build_poster_teacher(args, device):
    poster_root = Path(args.poster_root).resolve()
    checkpoint_path = Path(args.teacher_checkpoint).resolve()
    ir_weight = Path(args.poster_ir_weight).resolve()
    landmark_weight = Path(args.poster_landmark_weight).resolve()
    for asset in (checkpoint_path, ir_weight, landmark_weight):
        if not asset.is_file():
            raise FileNotFoundError(f'POSTER++ asset not found: {asset}')

    sys.path.insert(0, str(poster_root))
    try:
        from models.PosterV2_7cls import pyramid_trans_expr2
    except ImportError as exc:
        raise ImportError(
            f'cannot import POSTER++ from {poster_root}'
        ) from exc

    teacher = pyramid_trans_expr2(
        img_size=224,
        num_classes=args.num_classes,
        ir_pretrain_path=str(ir_weight),
        mobilefacenet_pretrain_path=str(landmark_weight),
    )
    checkpoint = load_poster_checkpoint(checkpoint_path, torch.device('cpu'))
    state = strip_module_prefix(checkpoint_state(checkpoint))
    incompatible = teacher.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            'POSTER++ teacher checkpoint is not architecture-compatible: '
            f'missing={len(incompatible.missing_keys)}, '
            f'unexpected={len(incompatible.unexpected_keys)}'
        )
    teacher.to(device).eval()
    best_acc = checkpoint.get('best_acc') if isinstance(checkpoint, dict) else None
    provenance = {
        'type': 'poster',
        'poster_root': str(poster_root),
        'checkpoint': str(checkpoint_path),
        'ir_pretrain': str(ir_weight),
        'landmark_pretrain': str(landmark_weight),
        'checkpoint_best_acc': (
            float(best_acc) if isinstance(best_acc, (int, float, torch.Tensor)) else None
        ),
        'student_validation_overlap_note': (
            'The public teacher may have used the official training pool, '
            'which includes the student internal validation partition. '
            'Teacher validation is a compatibility check, not an independent '
            'estimate of teacher generalization.'
        ),
    }
    return teacher, provenance, {}


class SelfTeacherWrapper(nn.Module):
    """Expose a same-architecture checkpoint as a logit-only teacher."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def eval(self):
        self.model.eval()
        return super().eval()

    def parameters(self, recurse=True):
        return self.model.parameters(recurse=recurse)

    def forward(self, images):
        return self.model(images, return_dict=True)['logits']


def build_self_teacher(args, device):
    """Build a frozen same-architecture teacher from a previous run.

    This exists for strictly matched Self-KD baselines: the teacher is the
    best checkpoint of a prior generation trained with the identical recipe.
    """
    if not args.self_teacher_run:
        raise ValueError('self-teacher mode requires --self-teacher-run')
    run_dir = Path(args.self_teacher_run).resolve()
    config_path = run_dir / 'run_config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'run_config.json not found: {config_path}')
    with config_path.open('r', encoding='utf-8') as handle:
        config = json.load(handle)
    checkpoint_path = (
        Path(args.self_teacher_checkpoint).resolve()
        if args.self_teacher_checkpoint
        else run_dir / 'best_model.pth'
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f'self-teacher checkpoint not found: {checkpoint_path}'
        )
    reconstruction = dict(config)
    if str(reconstruction.get('model_size', '')).startswith(
        ('mobilenet_v3_', 'timm_')
    ):
        reconstruction['pretrained_backbone'] = 'none'
    model = create_model_from_config(reconstruction)
    checkpoint = load_checkpoint(checkpoint_path, torch.device('cpu'))
    incompatible = model.load_state_dict(
        strip_module_prefix(checkpoint_state(checkpoint)), strict=False
    )
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            'self-teacher checkpoint is not architecture-compatible: '
            f'missing={len(incompatible.missing_keys)}, '
            f'unexpected={len(incompatible.unexpected_keys)}'
        )
    teacher = SelfTeacherWrapper(model).to(device)
    teacher.eval()
    provenance = {
        'type': 'self',
        'run_dir': str(run_dir),
        'checkpoint': str(checkpoint_path),
        'model_size': config.get('model_size'),
        'teacher_val_accuracy': config.get('teacher_validation', {}).get(
            'accuracy'
        ) if isinstance(config.get('teacher_validation'), dict) else None,
    }
    return teacher, provenance


def affectnet_to_project_permutation():
    """Index list mapping AffectNet-native logits onto project class order."""
    permutation = [0] * 7
    for native, project in AFFECTNET_TO_PROJECT.items():
        permutation[project] = native
    return permutation


class TeacherLabelPermute(nn.Module):
    """Wrap a teacher so its logits follow the project class order."""

    def __init__(self, teacher, permutation):
        super().__init__()
        self.teacher = teacher
        self.register_buffer(
            'permutation', torch.tensor(permutation, dtype=torch.long)
        )

    def eval(self):
        self.teacher.eval()
        return super().eval()

    def parameters(self, recurse=True):
        return self.teacher.parameters(recurse=recurse)

    def forward(self, images):
        output = self.teacher(images)
        if isinstance(output, dict):
            output = dict(output)
            output['logits'] = output['logits'][:, self.permutation]
            return output
        if isinstance(output, (tuple, list)):
            return (output[0][:, self.permutation],) + tuple(output[1:])
        return output[:, self.permutation]


class ExternalDistillDataset(Dataset):
    """Adapter exposing the RAF-DB dataset interface over external records."""

    def __init__(self, records, transform, num_classes=7):
        self.records = records
        self.transform = transform
        counts = Counter(record['label'] for record in records)
        self.class_counts = torch.tensor(
            [counts[index] for index in range(num_classes)], dtype=torch.long
        )
        self.mask_manifest = None
        self.sampler_manifest = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(record['path']).convert('RGB')
        bbox = record.get('bbox')
        if bbox is not None:
            left, top, width, height = bbox
            left = max(0.0, min(float(image.width - 1), left))
            top = max(0.0, min(float(image.height - 1), top))
            right = max(left + 1.0, min(float(image.width), left + width))
            bottom = max(top + 1.0, min(float(image.height), top + height))
            image = image.crop((left, top, right, bottom))
        return self.transform(image), int(record['label'])


def build_affectnet_loaders(args):
    """Build stratified AffectNet-7/8 loaders mirroring the RAF-DB interface."""
    from ..external_emotion_dataset import (
        read_affectnet_csv,
        stratified_records,
    )

    num_classes = int(args.num_classes)
    root = Path(args.affectnet_root).resolve()
    records = read_affectnet_csv(
        root / 'labels' / 'training.csv',
        root / 'extracted' / 'Manually_Annotated_Images',
        split='train',
        num_classes=num_classes,
    )
    records = [record for record in records if Path(record['path']).is_file()]
    if not records:
        raise RuntimeError('no AffectNet training records found on disk')
    train_records, val_records = stratified_records(
        records, validation_ratio=args.val_ratio, seed=args.split_seed,
        num_classes=num_classes,
    )
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    train_dataset = ExternalDistillDataset(
        train_records, train_transform, num_classes=num_classes
    )
    val_dataset = ExternalDistillDataset(
        val_records, val_transform, num_classes=num_classes
    )
    counts = train_dataset.class_counts.to(torch.float64)
    labels = torch.tensor(
        [record['label'] for record in train_records], dtype=torch.long
    )
    sample_weights = (1.0 / counts)[labels]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(train_dataset), replacement=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, train_dataset, val_loader, val_dataset


def build_ferplus_loaders(args):
    """Build optional eight-class training loaders. The paper uses tools/evaluate_ferplus.py for transfer.

    Expects <ferplus-root>/processed/{train,val} prepared by
    a separate FERPlus training data preparation step (majority-vote 8-class protocol, stratified
    85/15 internal split, seed 42). Class order is the alphabetical
    ImageFolder order: anger, contempt, disgust, fear, happiness, neutral,
    sadness, surprise.
    """
    root = Path(args.ferplus_root).resolve() / 'processed'
    num_classes = int(args.num_classes)

    def scan_records(split):
        records = []
        split_dir = root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f'FERPlus split not found: {split_dir} '
                '(run a separate FERPlus training data preparation step first)'
            )
        class_names = sorted(
            d.name for d in split_dir.iterdir() if d.is_dir()
        )
        if len(class_names) != num_classes:
            raise RuntimeError(
                f'FERPlus {split} has {len(class_names)} classes, '
                f'expected {num_classes}'
            )
        for label, class_name in enumerate(class_names):
            for path in sorted((split_dir / class_name).iterdir()):
                if path.is_file():
                    records.append({'path': str(path), 'label': label})
        if not records:
            raise RuntimeError(f'no FERPlus records found in {split_dir}')
        return records

    train_records = scan_records('train')
    val_records = scan_records('val')
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    train_dataset = ExternalDistillDataset(
        train_records, train_transform, num_classes=num_classes
    )
    val_dataset = ExternalDistillDataset(
        val_records, val_transform, num_classes=num_classes
    )
    counts = train_dataset.class_counts.to(torch.float64)
    labels = torch.tensor(
        [record['label'] for record in train_records], dtype=torch.long
    )
    sample_weights = (1.0 / counts)[labels]
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=len(train_dataset), replacement=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, train_dataset, val_loader, val_dataset


def freeze_teacher(teacher):
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)


def teacher_logits(teacher, images):
    output = teacher(images)
    if isinstance(output, dict):
        return output['logits']
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def kd_loss(student_logits, target_logits, temperature):
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(target_logits / temperature, dim=1)
    return F.kl_div(
        student_log_prob,
        teacher_prob,
        reduction='batchmean',
    ) * temperature ** 2


def kd_loss_per_sample(student_logits, target_logits, temperature):
    """Return one KL value per sample for class-aware KD weighting."""
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(target_logits / temperature, dim=1)
    return F.kl_div(
        student_log_prob, teacher_prob, reduction='none'
    ).sum(dim=1) * temperature ** 2


def cat_kd_confidence(teacher_logits, temperature):
    """Per-sample teacher confidence (max probability at the base temperature).

    Confidence-Aware Temperature KD (CAT-KD): high-confidence samples are
    distilled with the base temperature at full weight; low-confidence
    samples (where the teacher may itself be wrong) get a higher temperature
    and a reduced distillation weight so the hard labels dominate.
    """
    with torch.no_grad():
        probs = F.softmax(teacher_logits / temperature, dim=1)
        return probs.max(dim=1).values


def kd_loss_cat_per_sample(student_logits, target_logits, temperatures):
    """Per-sample KL distillation with per-sample temperatures (CAT-KD)."""
    temp = temperatures.clamp_min(1e-4).unsqueeze(1)
    student_log_prob = F.log_softmax(student_logits / temp, dim=1)
    teacher_prob = F.softmax(target_logits / temp, dim=1)
    return (
        F.kl_div(student_log_prob, teacher_prob, reduction='none').sum(dim=1)
        * temperatures ** 2
    )


def kd_loss_tail_per_sample(student_logits, target_logits, temperature,
                            class_weights):
    """Historical weighted KD with class-frequency teacher reweighting.

    Tail-KD: each class component of the teacher distribution is weighted by
    w_c = (n_max / n_c) ** gamma so tail-class structure in the soft labels
    contributes more to the distillation gradient. The weighting is
    renormalized per sample. This retains the original teacher entropy term:
    its student gradient equals KL(normalize(w*q) || p), but the returned
    value differs by a teacher-only constant and can be negative. Retain it
    unchanged for checkpoint reproducibility; new objectives use strict KL.
    """
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(target_logits / temperature, dim=1)
    weights = torch.as_tensor(
        class_weights, dtype=teacher_prob.dtype, device=teacher_prob.device
    ).unsqueeze(0)
    per_class = teacher_prob * (
        teacher_prob.clamp_min(1e-8).log() - student_log_prob
    )
    normalizer = (teacher_prob * weights).sum(dim=1).clamp_min(1e-8)
    return (
        (per_class * weights).sum(dim=1) / normalizer
    ) * temperature ** 2


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def classification_loss_per_sample(criterion, inputs, targets):
    """Evaluate supported classification criteria without reducing the batch."""
    if isinstance(criterion, nn.CrossEntropyLoss):
        return F.cross_entropy(
            inputs, targets, reduction='none',
            label_smoothing=criterion.label_smoothing,
            weight=criterion.weight,
        )
    if isinstance(criterion, FocalLoss):
        base = F.cross_entropy(
            inputs, targets, reduction='none',
            label_smoothing=criterion.label_smoothing,
        )
        probability = F.softmax(inputs, dim=1).gather(
            1, targets.unsqueeze(1)
        ).squeeze(1)
        values = (1.0 - probability).pow(criterion.gamma) * base
        if criterion.alpha is not None:
            values = criterion.alpha[targets] * values
        return values
    if isinstance(criterion, LogitAdjustedCrossEntropy):
        return F.cross_entropy(
            inputs + criterion.logit_bias, targets, reduction='none',
            label_smoothing=criterion.label_smoothing,
        )
    if isinstance(criterion, LDAMLoss):
        adjusted = inputs.clone()
        rows = torch.arange(inputs.size(0), device=inputs.device)
        adjusted[rows, targets] -= criterion.margins[targets]
        return F.cross_entropy(
            criterion.scale * adjusted, targets, reduction='none',
            label_smoothing=criterion.label_smoothing,
        )
    raise TypeError(
        f'criterion {type(criterion).__name__} does not expose per-sample loss'
    )


def minority_same_class_mixup(images, labels, semantic_targets=None,
                              alpha=0.2, probability=0.5):
    """Mix only same-label Fear/Fear or Disgust/Disgust pairs in a batch."""
    if alpha <= 0 or probability <= 0:
        return images, semantic_targets, False
    output = images.clone()
    output_targets = (
        semantic_targets.clone() if semantic_targets is not None else None
    )
    changed = False
    for class_index in (1, 2):
        positions = torch.where(labels.eq(class_index))[0]
        if positions.numel() < 2 or float(torch.rand((), device=images.device)) >= probability:
            continue
        order = positions[torch.randperm(positions.numel(), device=images.device)]
        lam = float(np.random.beta(alpha, alpha))
        output[positions] = (
            lam * images[positions] + (1.0 - lam) * images[order]
        )
        if output_targets is not None:
            output_targets[positions] = (
                lam * semantic_targets[positions]
                + (1.0 - lam) * semantic_targets[order]
            )
        changed = True
    return output, output_targets, changed


def minority_safe_mixup_data(images, labels, alpha=0.2,
                             semantic_targets=None):
    """Apply cross-class MixUp only to non-Fear/Disgust samples."""
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    protected = labels.eq(1) | labels.eq(2)
    majority = torch.where(~protected)[0]
    index = torch.arange(images.size(0), device=images.device)
    if majority.numel() > 1:
        index[majority] = majority[
            torch.randperm(majority.numel(), device=images.device)
        ]
    mixed_images = images.clone()
    mixed_images[majority] = (
        lam * images[majority] + (1.0 - lam) * images[index[majority]]
    )
    output = (mixed_images, labels, labels[index], lam)
    if semantic_targets is not None:
        mixed_targets = semantic_targets.clone()
        mixed_targets[majority] = (
            lam * semantic_targets[majority]
            + (1.0 - lam) * semantic_targets[index[majority]]
        )
        output = output + (mixed_targets,)
    return output


def minority_safe_cutmix_data(images, labels, alpha=1.0,
                              semantic_targets=None):
    """Apply a shared CutMix box only to non-Fear/Disgust samples."""
    sampled_lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    protected = labels.eq(1) | labels.eq(2)
    majority = torch.where(~protected)[0]
    index = torch.arange(images.size(0), device=images.device)
    if majority.numel() > 1:
        index[majority] = majority[
            torch.randperm(majority.numel(), device=images.device)
        ]
    x1, y1, x2, y2 = rand_bbox(images.size(), sampled_lam)
    mixed_images = images.clone()
    mixed_images[majority, :, y1:y2, x1:x2] = images[
        index[majority], :, y1:y2, x1:x2
    ]
    area = (x2 - x1) * (y2 - y1)
    lam = 1.0 - area / (images.size(-1) * images.size(-2))
    output = (mixed_images, labels, labels[index], lam)
    if semantic_targets is not None:
        mixed_targets = semantic_targets.clone()
        mixed_targets[majority, :, y1:y2, x1:x2] = semantic_targets[
            index[majority], :, y1:y2, x1:x2
        ]
        output = output + (mixed_targets,)
    return output


def balanced_teacher_logits(target_logits, class_counts, tau):
    """Remove the training prior from teacher logits for Balanced-KD."""
    if tau == 0.0:
        return target_logits
    counts = target_logits.new_tensor(class_counts)
    priors = counts / counts.sum()
    return target_logits - float(tau) * priors.clamp_min(1e-8).log()


def effective_number_weights(class_counts, beta=0.9999):
    """Return inverse effective-number weights normalized to mean one."""
    if beta < 0.0 or beta >= 1.0:
        raise ValueError('effective-number beta must be in [0, 1)')
    counts = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1.0)
    if beta == 0.0:
        weights = torch.ones_like(counts)
    else:
        weights = (1.0 - beta) / (1.0 - beta ** counts)
    return weights / weights.mean().clamp_min(1e-8)


def rebalanced_smooth_targets(labels, class_counts, alpha=0.10,
                              beta=0.9999):
    """Build RSL targets with class-aware off-diagonal mass."""
    if not 0.0 <= alpha < 1.0:
        raise ValueError('RSL alpha must be in [0, 1)')
    weights = effective_number_weights(class_counts, beta).to(labels.device)
    num_classes = weights.numel()
    targets = F.one_hot(labels, num_classes=num_classes).to(weights.dtype)
    if alpha == 0.0:
        return targets
    off_diagonal = weights.unsqueeze(0).expand(labels.numel(), -1).clone()
    off_diagonal.scatter_(1, labels.unsqueeze(1), 0.0)
    off_diagonal = off_diagonal / off_diagonal.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return (1.0 - alpha) * targets + alpha * off_diagonal


def soft_target_cross_entropy(logits, targets):
    if logits.shape != targets.shape:
        raise ValueError(
            f'logits and soft targets must have the same shape, got '
            f'{tuple(logits.shape)} and {tuple(targets.shape)}'
        )
    return -(targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def rsl_mixed_loss(logits, labels, labels_a=None, labels_b=None, lam=1.0,
                   class_counts=None, alpha=0.10, beta=0.9999):
    """RSL for hard or linearly mixed labels."""
    if class_counts is None or alpha <= 0.0:
        if labels_a is None:
            return F.cross_entropy(logits, labels)
        return lam * F.cross_entropy(logits, labels_a) + (1.0 - lam) * F.cross_entropy(logits, labels_b)
    target = rebalanced_smooth_targets(labels, class_counts, alpha, beta)
    if labels_a is not None:
        target_a = rebalanced_smooth_targets(labels_a, class_counts, alpha, beta)
        target_b = rebalanced_smooth_targets(labels_b, class_counts, alpha, beta)
        target = lam * target_a + (1.0 - lam) * target_b
    return soft_target_cross_entropy(logits, target)


def rebalanced_attention_consistency(attention_maps, flipped_maps,
                                     class_counts, beta=0.9999):
    """RAC: class-CAM flip consistency weighted by effective number."""
    if attention_maps is None or flipped_maps is None:
        raise ValueError('RAC requires original and flipped attention maps')
    aligned = torch.flip(flipped_maps, dims=(-1,))
    if attention_maps.shape != aligned.shape:
        raise ValueError('RAC maps must have identical shapes')
    weights = effective_number_weights(class_counts, beta).to(attention_maps.device)
    per_class = (attention_maps - aligned).square().mean(dim=(0, 2, 3))
    return (per_class * weights.to(per_class.dtype)).mean()


def hierarchy_targets(labels):
    """Map RAF-DB labels to coarse valence and negative subtype labels."""
    # RAF order: Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral.
    coarse = torch.full_like(labels, 2)
    coarse[labels == 3] = 0  # Happiness
    negative = (
        labels.eq(1) | labels.eq(2) | labels.eq(4) | labels.eq(5)
    )
    coarse[negative] = 1
    subtype = torch.full_like(labels, -100)
    subtype[labels == 1] = 0
    subtype[labels == 2] = 1
    subtype[labels == 4] = 2
    subtype[labels == 5] = 3
    return coarse, subtype


class BalancedBCLHead(nn.Module):
    """Training-only BCL projection with EMA class-complement prototypes."""

    def __init__(self, feature_dim, projection_dim=128, num_classes=7,
                 momentum=0.9):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        self.num_classes = int(num_classes)
        self.momentum = float(momentum)
        self.register_buffer('prototypes', torch.zeros(num_classes, projection_dim))
        self.register_buffer('prototype_counts', torch.zeros(num_classes))

    def forward(self, features):
        return F.normalize(self.projection(features), dim=1)


def balanced_bcl_loss(embeddings, labels, head, temperature=0.07):
    """Class-averaged contrastive/prototype loss used by the BCL ablation."""
    if temperature <= 0:
        raise ValueError('BCL temperature must be positive')
    embeddings = F.normalize(embeddings, dim=1)
    losses = []
    prototype_snapshot = head.prototypes.detach().clone()
    present_classes = labels.unique(sorted=True)
    class_means = {}
    for class_index in present_classes:
        mask = labels.eq(class_index)
        class_mean = F.normalize(embeddings[mask].mean(dim=0), dim=0)
        class_means[int(class_index.item())] = class_mean
        prototype_snapshot[int(class_index.item())] = class_mean.detach()
        if head.training:
            with torch.no_grad():
                index = int(class_index.item())
                count = head.prototype_counts[index]
                momentum = head.momentum if count > 0 else 0.0
                head.prototypes[index].mul_(momentum).add_(
                    class_mean.detach(), alpha=1.0 - momentum
                )
                head.prototype_counts[index] += int(mask.sum().item())
    for class_index in present_classes:
        mask = labels.eq(class_index)
        logits = embeddings[mask] @ prototype_snapshot.t() / temperature
        losses.append(F.cross_entropy(
            logits,
            torch.full(
                (int(mask.sum().item()),), int(class_index.item()),
                dtype=torch.long, device=labels.device,
            ),
        ))
    if not losses:
        return embeddings.sum() * 0.0
    return torch.stack(losses).mean()


class ProCoLiteHead(nn.Module):
    """Training-only projection and EMA prototypes for ProCo-lite."""

    def __init__(self, feature_dim, projection_dim=128, num_classes=7,
                 momentum=0.95):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )
        self.num_classes = int(num_classes)
        self.momentum = float(momentum)
        self.register_buffer(
            'prototypes', torch.zeros(num_classes, projection_dim)
        )
        self.register_buffer('prototype_counts', torch.zeros(num_classes))

    def forward(self, features):
        return F.normalize(self.projection(features), dim=1)


def proco_lite_loss(embeddings, labels, head, temperature=0.07):
    """Class-balanced prototype CE with finite singleton-class gradients."""
    if temperature <= 0:
        raise ValueError('ProCo-lite temperature must be positive')
    embeddings = F.normalize(embeddings, dim=1)
    present_classes = labels.unique(sorted=True)
    if present_classes.numel() == 0:
        return embeddings.sum() * 0.0

    prototypes = head.prototypes.detach().clone()
    for class_tensor in present_classes:
        class_index = int(class_tensor.item())
        mask = labels.eq(class_index)
        class_mean = F.normalize(embeddings[mask].mean(dim=0), dim=0)
        prototypes[class_index] = class_mean
        if head.training:
            with torch.no_grad():
                momentum = (
                    head.momentum
                    if bool(head.prototype_counts[class_index] > 0) else 0.0
                )
                head.prototypes[class_index].mul_(momentum).add_(
                    class_mean.detach(), alpha=1.0 - momentum
                )
                head.prototype_counts[class_index] += int(mask.sum())

    valid = head.prototype_counts.gt(0)
    valid[present_classes] = True
    valid_indices = torch.where(valid)[0]
    remap = torch.full(
        (head.num_classes,), -1, dtype=torch.long, device=labels.device
    )
    remap[valid_indices] = torch.arange(
        valid_indices.numel(), device=labels.device
    )
    losses = []
    for class_tensor in present_classes:
        class_index = int(class_tensor.item())
        mask = labels.eq(class_index)
        logits = embeddings[mask] @ prototypes[valid_indices].t() / temperature
        targets = torch.full(
            (int(mask.sum()),), int(remap[class_index]),
            dtype=torch.long, device=labels.device,
        )
        losses.append(F.cross_entropy(logits, targets))
    return torch.stack(losses).mean()


class BalancedSupConHead(nn.Module):
    """Training-only projection head for balanced supervised contrastive loss."""

    def __init__(self, feature_dim, projection_dim=128):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, projection_dim),
            nn.LayerNorm(projection_dim),
        )

    def forward(self, features):
        return F.normalize(self.projection(features), dim=1)


def balanced_supcon_loss(embeddings, labels, temperature=0.1):
    """Average supervised contrastive loss equally over represented classes."""
    if temperature <= 0:
        raise ValueError('SupCon temperature must be positive')
    similarity = embeddings @ embeddings.t() / float(temperature)
    identity = torch.eye(
        embeddings.shape[0], dtype=torch.bool, device=embeddings.device
    )
    positives = labels[:, None].eq(labels[None, :]) & ~identity
    logits_mask = ~identity
    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    exp_logits = similarity.exp() * logits_mask.to(similarity.dtype)
    log_prob = similarity - exp_logits.sum(dim=1, keepdim=True).clamp_min(
        1e-12
    ).log()
    positive_count = positives.sum(dim=1)
    valid = positive_count > 0
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    anchor_loss = -(
        (log_prob * positives.to(log_prob.dtype)).sum(dim=1)
        / positive_count.clamp_min(1)
    )
    class_losses = []
    for class_index in labels[valid].unique(sorted=True):
        class_mask = valid & labels.eq(class_index)
        class_losses.append(anchor_loss[class_mask].mean())
    return torch.stack(class_losses).mean()


def minority_feature_contrastive_loss(embeddings, labels, temperature=0.1,
                                      minority_classes=(1, 2)):
    """Contrastive feature separation anchored on minority classes.

    Only Fear/Disgust anchors contribute to the objective.  This keeps the
    extra gradient focused on the two classes with the fewest RAF-DB samples,
    while all other samples remain available as negatives.  The caller can
    concatenate a horizontal-flip view, so even a singleton tail sample has a
    same-class positive without changing the deployed model.
    """
    if temperature <= 0:
        raise ValueError('minority contrastive temperature must be positive')
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError('minority contrastive inputs must be 2D/1D')
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError('minority contrastive batch dimensions must match')
    if embeddings.shape[0] < 2:
        return embeddings.sum() * 0.0
    embeddings = F.normalize(embeddings, dim=1)
    similarity = embeddings @ embeddings.t() / float(temperature)
    identity = torch.eye(
        embeddings.shape[0], dtype=torch.bool, device=embeddings.device
    )
    minority = torch.zeros_like(labels, dtype=torch.bool)
    for class_index in minority_classes:
        minority |= labels.eq(int(class_index))
    positives = (
        labels[:, None].eq(labels[None, :])
        & minority[:, None]
        & minority[None, :]
        & ~identity
    )
    positive_count = positives.sum(dim=1)
    valid = minority & positive_count.gt(0)
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    logits = similarity.masked_fill(
        identity, torch.finfo(similarity.dtype).min
    )
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    anchor_loss = -(
        log_prob.masked_fill(~positives, 0.0).sum(dim=1)
        / positive_count.clamp_min(1)
    )
    return anchor_loss[valid].mean()


def distillation_retention_eligible(metrics, reference, tail_recall_max_drop=None):
    eligible, details = head_retention_eligible(metrics, reference)
    if tail_recall_max_drop is not None:
        for name in ('fear', 'disgust'):
            if details['deltas']['class_recall'][name] < -tail_recall_max_drop - 1e-10:
                details['reasons'].append(f'tail_recall_drop:{name}')
                eligible = False
        details['thresholds']['tail_each_recall_max_drop'] = tail_recall_max_drop
        details['eligible'] = eligible
    return eligible, details


def distillation_selection_score(metrics, selection_metric,
                                 accuracy_floor=85.7, retention_reference=None,
                                 tail_recall_max_drop=None):
    """Rank a validation metric only among Accuracy-eligible checkpoints."""
    metric = (
        'mean_class_acc' if selection_metric == 'constrained_mca'
        else selection_metric
    )
    eligible = metrics['accuracy'] >= accuracy_floor
    if retention_reference is not None:
        retention_ok, _details = distillation_retention_eligible(
            metrics, retention_reference, tail_recall_max_drop
        )
        eligible = eligible and retention_ok
    if not eligible:
        return -1000.0 + float(metrics[metric])
    score = float(metrics[metric])
    if selection_metric == 'constrained_mca':
        score += 1e-3 * float(metrics['macro_f1'])
    return score


def label_conditioned_kd_per_sample(student_logits, target_logits, targets,
                                    args):
    """Label-aware adaptations; branch distillation retains ordinary KD."""
    mode = args.logit_kd_mode
    if mode == 'dkd':
        target_loss, correlation_loss = dkd_components_per_sample(
            student_logits, target_logits, targets, args.temperature
        )
        return args.dkd_alpha * target_loss + args.dkd_beta * correlation_loss
    if mode == 'refined':
        return refined_kd_per_sample(
            student_logits, target_logits, targets, args.temperature,
            alpha=args.dkd_alpha, beta=args.dkd_beta,
        )
    if mode in ('bounded_target', 'bounded_target_dkd'):
        return bounded_target_kd_per_sample(
            student_logits, target_logits, targets, args.temperature,
            args.train_class_counts, gamma=args.target_kd_gamma,
            max_shift=args.target_kd_max_shift,
            tail_ratio=args.target_kd_tail_ratio,
            decoupled=mode == 'bounded_target_dkd',
            alpha=args.dkd_alpha, beta=args.dkd_beta,
        )
    raise ValueError(f'Not a label-conditioned KD mode: {mode}')


@torch.no_grad()
def evaluate_teacher(teacher, data_loader, device, num_classes):
    teacher.eval()
    all_predictions = []
    all_labels = []
    total_loss = 0.0
    for batch in data_loader:
        images, labels, _semantic_masks = unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            logits = teacher_logits(teacher, images)
            loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()
        all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    labels_array = np.asarray(all_labels)
    predictions_array = np.asarray(all_predictions)
    class_ids = np.arange(num_classes)
    matrix = confusion_matrix(labels_array, predictions_array, labels=class_ids)
    totals = matrix.sum(axis=1)
    class_accuracy = np.divide(
        matrix.diagonal(),
        totals,
        out=np.zeros(num_classes, dtype=np.float64),
        where=totals > 0,
    ) * 100.0
    return {
        'loss': total_loss / max(1, len(data_loader)),
        'accuracy': float(100.0 * np.mean(predictions_array == labels_array)),
        'mean_class_acc': float(class_accuracy.mean()),
        'macro_f1': float(100.0 * f1_score(
            labels_array,
            predictions_array,
            labels=class_ids,
            average='macro',
            zero_division=0,
        )),
        'class_acc': class_accuracy,
        'confusion_matrix': matrix,
    }


def train_distillation_epoch(student, teacher, train_loader,
                             criterion, optimizer, scheduler, scaler, ema,
                             device, args, supcon_head=None, bcl_head=None,
                             proco_head=None):
    student.train()
    if teacher is not None:
        teacher.eval()
    optimizer.zero_grad(set_to_none=True)
    spatial_weight = spatial_kd_coefficient(args)
    spatial_active = spatial_weight > 0
    totals = {
        'loss': 0.0,
        'hard_loss': 0.0,
        'logit_kd_loss': 0.0,
        'branch_kd_loss': 0.0,
        'minority_boundary_loss': 0.0,
        'mask_soft_ce': 0.0,
        'mask_dice_loss': 0.0,
        'mask_ebst_consistency': 0.0,
        'mask_flip_loss': 0.0,
        'mask_fusion_strength': 0.0,
        'mask_effective_ce_weight': 0.0,
        'mask_effective_dice_weight': 0.0,
        'mask_effective_consistency_weight': 0.0,
        'mask_v3_token_aux': 0.0,
        'mask_v3_token_consistency': 0.0,
        'mask_v3_local_loss': 0.0,
        'mask_v3_reconstruction': 0.0,
        'mask_v3_diversity': 0.0,
        'valence_classification_loss': 0.0,
        'valence_consistency_loss': 0.0,
        'valence_area_loss': 0.0,
        'valence_fusion_strength': 0.0,
        'eac_loss': 0.0,
        'supcon_loss': 0.0,
        'bcl_loss': 0.0,
        'proco_loss': 0.0,
        'minority_contrastive_loss': 0.0,
        'balpoe_loss': 0.0,
        'hierarchy_coarse_loss': 0.0,
        'hierarchy_subtype_loss': 0.0,
        'rac_loss': 0.0,
    }
    total_correct = 0.0
    if spatial_active:
        totals.update(spatial_kd_loss=0.0, effective_spatial_kd_weight=0.0)
    total_samples = 0
    optimizer_steps = 0
    optimizer_attempts = 0
    gradient_norms = []
    amp_overflow_steps = 0
    (
        effective_mixup_prob,
        effective_cutmix_prob,
        effective_mixup_alpha,
        effective_cutmix_alpha,
    ) = progressive_mixcut_schedule(args)
    needs_valence_flip = (
        args.mask_mode == 'semantic_v4'
        and valence_training_schedule(args)['consistency_weight'] > 0.0
    )
    needs_rac_flip = getattr(args, 'rac_weight', 0.0) > 0.0
    needs_contrastive_flip = (
        bcl_head is not None
        or proco_head is not None
        or getattr(args, 'minority_contrastive_weight', 0.0) > 0.0
    )

    for batch_index, batch in enumerate(train_loader):
        images, labels, semantic_masks = unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        semantic_targets = None
        if semantic_masks is not None:
            semantic_targets = semantic_targets_from_labels(
                semantic_masks.to(device, non_blocking=True)
            )
        if args.mask_mode in SEMANTIC_MASK_MODES and semantic_targets is None:
            raise RuntimeError('semantic mask distillation batch has no target')
        mixed = False
        labels_a = labels_b = None
        lam = 1.0
        minority_mixed = False
        if getattr(args, 'minority_augmentation', False):
            images, semantic_targets, minority_mixed = minority_same_class_mixup(
                images, labels, semantic_targets,
                alpha=args.minority_same_class_mixup_alpha,
                probability=args.minority_same_class_mixup_prob,
            )
        augmentation_draw = np.random.rand()
        contains_minority = bool(labels.eq(1).any() or labels.eq(2).any())
        protect_minority = (
            contains_minority and (
                getattr(args, 'minority_augmentation', False)
                or getattr(args, 'balance_method', 'none') == 'class_aware_batch'
            )
        )
        if (
            not minority_mixed and args.use_cutmix
            and augmentation_draw < effective_cutmix_prob
        ):
            mixed_output = (
                minority_safe_cutmix_data(
                    images, labels, effective_cutmix_alpha, semantic_targets
                ) if protect_minority else cutmix_data(
                    images, labels, effective_cutmix_alpha, semantic_targets
                )
            )
            images, labels_a, labels_b, lam = mixed_output[:4]
            if semantic_targets is not None:
                semantic_targets = mixed_output[4]
            mixed = True
        elif (
            not minority_mixed and args.use_mixup
            and augmentation_draw < effective_cutmix_prob + effective_mixup_prob
        ):
            mixed_output = (
                minority_safe_mixup_data(
                    images, labels, effective_mixup_alpha, semantic_targets
                ) if protect_minority else mixup_data(
                    images, labels, effective_mixup_alpha, semantic_targets
                )
            )
            images, labels_a, labels_b, lam = mixed_output[:4]
            if semantic_targets is not None:
                semantic_targets = mixed_output[4]
            mixed = True

        with torch.no_grad():
            if teacher is not None and not spatial_active:
                with torch.autocast(
                    device_type=device.type,
                    enabled=args.use_amp,
                ):
                    target_logits = teacher_logits(teacher, images)
            else:
                target_logits = None

        with torch.autocast(device_type=device.type, enabled=args.use_amp):
            token_keep_mask = (
                student.make_token_keep_mask(
                    labels,
                    labels_a if mixed else None,
                    labels_b if mixed else None,
                )
                if hasattr(student, 'make_token_keep_mask') else None
            )
            if spatial_active:
                student_output, target_logits, spatial_per_sample = spatial_kd_forward_pair(
                    student, teacher, images, mode=args.spatial_kd_mode,
                    student_kwargs=({'token_keep_mask': token_keep_mask}
                                    if token_keep_mask is not None else None),
                )
            else:
                student_output = (
                    student(
                        images, return_dict=True,
                        token_keep_mask=token_keep_mask,
                    ) if token_keep_mask is not None else
                    student(images, return_dict=True)
                )
            logits = student_output['logits']
            scale_logits = student_output['scale_logits']
            gated_kd = getattr(args, 'minority_kd_mode', 'none') == 'gated'
            if gated_kd:
                sample_hard_weight = torch.where(
                    labels.eq(1) | labels.eq(2),
                    logits.new_tensor(args.minority_hard_label_weight),
                    logits.new_tensor(args.hard_label_weight),
                )
                sample_logit_weight = torch.where(
                    labels.eq(1) | labels.eq(2),
                    logits.new_tensor(args.minority_logit_kd_weight),
                    logits.new_tensor(args.logit_kd_weight),
                )
                sample_branch_weight = torch.where(
                    labels.eq(1) | labels.eq(2),
                    logits.new_tensor(args.minority_branch_kd_weight),
                    logits.new_tensor(args.branch_kd_weight),
                )
                primary_hard = classification_loss_per_sample(
                    criterion, logits, labels
                )
                if mixed:
                    primary_hard = (
                        lam * classification_loss_per_sample(
                            criterion, logits, labels_a
                        ) + (1.0 - lam) * classification_loss_per_sample(
                            criterion, logits, labels_b
                        )
                    )
                hard_loss = weighted_mean(primary_hard, sample_hard_weight)
                if args.aux_loss_weight > 0 and scale_logits:
                    branch_hard = []
                    for branch in scale_logits:
                        branch_values = classification_loss_per_sample(
                            criterion, branch, labels
                        )
                        if mixed:
                            branch_values = (
                                lam * classification_loss_per_sample(
                                    criterion, branch, labels_a
                                ) + (1.0 - lam) * classification_loss_per_sample(
                                    criterion, branch, labels_b
                                )
                            )
                        branch_hard.append(weighted_mean(
                            branch_values, sample_hard_weight
                        ))
                    hard_loss = hard_loss + args.aux_loss_weight * sum(
                        branch_hard
                    ) / len(branch_hard)
            else:
                if args.rsl_alpha > 0.0:
                    hard_loss = rsl_mixed_loss(
                        logits, labels,
                        labels_a if mixed else None,
                        labels_b if mixed else None,
                        lam=lam,
                        class_counts=args.train_class_counts,
                        alpha=args.rsl_alpha,
                        beta=args.rsl_beta,
                    )
                else:
                    hard_loss = _apply_mixed_criterion(
                        criterion, logits, mixed, labels,
                        labels_a, labels_b, lam,
                    )
                if args.aux_loss_weight > 0 and scale_logits:
                    if args.rsl_alpha > 0.0:
                        hard_auxiliary = sum(
                            rsl_mixed_loss(
                                branch, labels,
                                labels_a if mixed else None,
                                labels_b if mixed else None,
                                lam=lam,
                                class_counts=args.train_class_counts,
                                alpha=args.rsl_alpha,
                                beta=args.rsl_beta,
                            ) for branch in scale_logits
                        ) / len(scale_logits)
                    else:
                        hard_auxiliary = sum(
                            _apply_mixed_criterion(
                                criterion, branch, mixed, labels,
                                labels_a, labels_b, lam,
                            )
                            for branch in scale_logits
                        ) / len(scale_logits)
                    hard_loss = hard_loss + args.aux_loss_weight * hard_auxiliary

            branch_loss = torch.zeros((), device=device)
            if target_logits is not None:
                kd_target_logits = balanced_teacher_logits(
                    target_logits,
                    args.train_class_counts,
                    args.kd_prior_tau
                    if args.kd_prior_mode == 'balanced' else 0.0,
                )
                if args.cat_kd:
                    # CAT-KD: per-sample temperature and distillation weight
                    # from the teacher's own confidence on mixed inputs.
                    cat_conf = cat_kd_confidence(
                        kd_target_logits, args.temperature
                    )
                    cat_temps = args.temperature * (
                        1.0 + (args.cat_kd_temp_scale - 1.0) * (1.0 - cat_conf)
                    )
                    cat_weight = (
                        args.cat_kd_min_weight
                        + (1.0 - args.cat_kd_min_weight) * cat_conf
                    )
                    logit_loss_values = kd_loss_cat_per_sample(
                        logits, kd_target_logits, cat_temps
                    )
                    if gated_kd:
                        logit_loss = weighted_mean(
                            logit_loss_values, sample_logit_weight * cat_weight
                        )
                    else:
                        logit_loss = (
                            cat_weight * logit_loss_values
                        ).mean()
                else:
                    if args.logit_kd_mode != 'standard':
                        logit_loss_values = label_conditioned_kd_per_sample(
                            logits, kd_target_logits,
                            labels_a if mixed else labels, args,
                        )
                        if mixed:
                            logit_loss_values = (
                                lam * logit_loss_values
                                + (1.0 - lam) * label_conditioned_kd_per_sample(
                                    logits, kd_target_logits, labels_b, args
                                )
                            )
                    elif args.tail_kd_gamma > 0:
                        logit_loss_values = kd_loss_tail_per_sample(
                            logits, kd_target_logits, args.temperature,
                            args.tail_class_weights,
                        )
                    else:
                        logit_loss_values = kd_loss_per_sample(
                            logits, kd_target_logits, args.temperature
                        )
                    logit_loss = (
                        weighted_mean(logit_loss_values, sample_logit_weight)
                        if gated_kd else logit_loss_values.mean()
                    )
                if args.branch_kd_weight > 0 and scale_logits:
                    branch_values = [
                        kd_loss_per_sample(
                            branch, kd_target_logits, args.temperature
                        )
                        for branch in scale_logits
                    ]
                    branch_loss = sum(
                        weighted_mean(values, sample_branch_weight)
                        if gated_kd else values.mean()
                        for values in branch_values
                    ) / len(branch_values)
            else:
                # Supervised-only mode (teacher-mode none): no KD terms.
                kd_target_logits = None
                logit_loss = torch.zeros((), device=device)
            logit_weight = args.logit_kd_weight
            if not scale_logits:
                logit_weight += args.branch_kd_weight
            # Gated-KD changes the per-sample emphasis inside each term. Keep
            # the approved global 0.4/0.5/0.1 distillation mixture so enabling
            # the gate does not silently multiply the whole objective.
            loss = (
                args.hard_label_weight * hard_loss
                + logit_weight * logit_loss
                + args.branch_kd_weight * branch_loss
            )
            if spatial_active:
                spatial_loss = spatial_per_sample.mean()
                probe_epoch = max(1, args.freeze_backbone_epochs)
                probe_path = Path(args.save_dir) / 'spatial_gradient_probe.json'
                if (getattr(args, 'training_epoch_index', 0) == probe_epoch
                        and batch_index == 0 and not probe_path.exists()):
                    diagnostic = spatial_gradient_diagnostic(
                        loss, spatial_loss, student.backbone.parameters(),
                        gradient_scale=float(scaler.get_scale()) if scaler is not None else 1.0,
                    )
                    diagnostic.update(
                        epoch=probe_epoch + 1, scope='one training batch only',
                        mode=args.spatial_kd_mode, effective_weight=spatial_weight,
                        base_loss=float(loss.detach()),
                        spatial_loss=float(spatial_loss.detach()),
                        mixed=bool(mixed), mix_lambda=float(lam),
                        teacher_has_grad=any(p.grad is not None for p in teacher.parameters()),
                        coefficient_chosen_from_probe=False,
                    )
                    with probe_path.open('x', encoding='utf-8') as handle:
                        json.dump(diagnostic, handle, indent=2, allow_nan=False)
                loss = loss + spatial_weight * spatial_loss
            expert_loss = logits.new_zeros(())
            expert_logits = student_output.get('expert_logits', [])
            if expert_logits and args.expert_loss_weight > 0.0:
                priors = logits.new_tensor(args.train_class_counts)
                log_prior = priors.div(priors.sum()).clamp_min(1e-8).log()
                expert_terms = []
                for expert, tau in zip(
                        expert_logits, student_output.get('expert_taus', ())):
                    adjusted = expert + float(tau) * log_prior
                    if args.rsl_alpha > 0.0:
                        expert_terms.append(rsl_mixed_loss(
                            adjusted, labels,
                            labels_a if mixed else None,
                            labels_b if mixed else None,
                            lam=lam,
                            class_counts=args.train_class_counts,
                            alpha=args.rsl_alpha,
                            beta=args.rsl_beta,
                        ))
                    else:
                        expert_terms.append(_apply_mixed_criterion(
                            criterion, adjusted, mixed, labels,
                            labels_a, labels_b, lam,
                        ))
                expert_loss = torch.stack(expert_terms).mean()
                loss = loss + args.expert_loss_weight * expert_loss

            hierarchy_coarse_loss = logits.new_zeros(())
            hierarchy_subtype_loss = logits.new_zeros(())
            if getattr(args, 'hierarchy_mode', 'none') == 'valence_negative':
                coarse_logits = student_output.get('hierarchy_coarse_logits')
                subtype_logits = student_output.get('hierarchy_subtype_logits')
                if coarse_logits is None or subtype_logits is None:
                    raise RuntimeError(
                        'hierarchy mode did not return auxiliary logits'
                    )
                coarse_target, subtype_target = hierarchy_targets(labels)
                if mixed:
                    coarse_a, _ = hierarchy_targets(labels_a)
                    coarse_b, _ = hierarchy_targets(labels_b)
                    coarse_prob = (
                        lam * F.one_hot(coarse_a, 3).float()
                        + (1.0 - lam) * F.one_hot(coarse_b, 3).float()
                    )
                    hierarchy_coarse_loss = soft_target_cross_entropy(
                        coarse_logits, coarse_prob
                    )
                else:
                    hierarchy_coarse_loss = F.cross_entropy(
                        coarse_logits, coarse_target
                    )
                valid_subtype = subtype_target.ge(0)
                if bool(valid_subtype.any()):
                    hierarchy_subtype_loss = F.cross_entropy(
                        subtype_logits[valid_subtype],
                        subtype_target[valid_subtype],
                    )
                loss = loss + args.hierarchy_coarse_weight * hierarchy_coarse_loss
                loss = loss + args.hierarchy_subtype_weight * hierarchy_subtype_loss
            boundary_loss = logits.new_zeros(())
            if (
                getattr(args, 'boundary_loss_weight', 0.0) > 0
                and (not mixed or protect_minority)
            ):
                boundary_loss = minority_boundary_loss(
                    logits, labels,
                    margin_fear=args.boundary_margin_fear,
                    margin_disgust=args.boundary_margin_disgust,
                )
                loss = loss + args.boundary_loss_weight * boundary_loss
            if supcon_head is not None:
                supcon_loss = balanced_supcon_loss(
                    supcon_head(student_output['features']),
                    labels,
                    temperature=args.supcon_temperature,
                )
                loss = loss + args.supcon_weight * supcon_loss
            else:
                supcon_loss = logits.new_zeros(())
            flipped_output = None
            eac_loss = logits.new_zeros(())
            bcl_loss = logits.new_zeros(())
            proco_loss = logits.new_zeros(())
            if (
                args.use_eac or needs_valence_flip
                or needs_rac_flip or needs_contrastive_flip
            ):
                attention_maps = student_output.get('attention_maps')
                if args.use_eac and attention_maps is None:
                    raise RuntimeError('EAC distillation requires attention maps')
                flipped_images = torch.flip(images, dims=(-1,))
                flipped_output = (
                    student(
                        flipped_images, return_dict=True,
                        token_keep_mask=token_keep_mask,
                    ) if token_keep_mask is not None else
                    student(flipped_images, return_dict=True)
                )
                if args.use_eac:
                    flipped_maps = flipped_output.get('attention_maps')
                    if flipped_maps is None:
                        raise RuntimeError(
                            'EAC flipped student output has no attention maps'
                        )
                    eac_loss = F.mse_loss(
                        attention_maps,
                        torch.flip(flipped_maps, dims=(-1,)),
                    )
                    loss = loss + args.eac_weight * eac_loss
            rac_loss = logits.new_zeros(())
            if needs_rac_flip:
                rac_loss = rebalanced_attention_consistency(
                    student_output.get('attention_maps'),
                    flipped_output.get('attention_maps'),
                    args.train_class_counts,
                    beta=args.rac_beta,
                )
                loss = loss + args.rac_weight * rac_loss
            if bcl_head is not None:
                bcl_embeddings = bcl_head(torch.cat([
                    student_output['features'],
                    flipped_output['features'],
                ], dim=0))
                bcl_loss = balanced_bcl_loss(
                    bcl_embeddings,
                    torch.cat([labels, labels], dim=0),
                    bcl_head,
                    temperature=args.bcl_temperature,
                )
                loss = loss + args.bcl_weight * bcl_loss
            else:
                bcl_loss = logits.new_zeros(())
            if proco_head is not None:
                proco_embeddings = proco_head(torch.cat([
                    student_output['features'],
                    flipped_output['features'],
                ], dim=0))
                proco_loss = proco_lite_loss(
                    proco_embeddings,
                    torch.cat([labels, labels], dim=0),
                    proco_head,
                    temperature=args.proco_temperature,
                )
                loss = loss + args.proco_weight * proco_loss
            else:
                proco_loss = logits.new_zeros(())
            minority_contrastive = logits.new_zeros(())
            if getattr(args, 'minority_contrastive_weight', 0.0) > 0.0:
                # Ordinary cross-class MixUp/CutMix changes the semantic
                # identity of majority samples. Tail samples are protected
                # when class-aware sampling or minority augmentation is used,
                # so only those batches receive this feature objective.
                if not mixed or protect_minority:
                    minority_embeddings = torch.cat([
                        student_output['features'],
                        flipped_output['features'],
                    ], dim=0)
                    minority_labels = torch.cat([labels, labels], dim=0)
                    minority_contrastive = minority_feature_contrastive_loss(
                        minority_embeddings,
                        minority_labels,
                        temperature=args.minority_contrastive_temperature,
                    )
                    loss = loss + (
                        args.minority_contrastive_weight
                        * minority_contrastive
                    )
            mask_components = None
            if args.mask_mode in SEMANTIC_MASK_MODES:
                mask_loss, mask_components = semantic_objective(
                    student,
                    student_output,
                    semantic_targets,
                    args,
                    flipped_output=flipped_output,
                    mixed=mixed,
                    labels=labels,
                    labels_a=labels_a,
                    labels_b=labels_b,
                    lam=lam,
                )
                loss = loss + mask_loss

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f'non-finite distillation loss at batch {batch_index + 1}'
            )
        totals['loss'] += float(loss.detach())
        totals['hard_loss'] += float(hard_loss.detach())
        totals['logit_kd_loss'] += float(logit_loss.detach())
        totals['branch_kd_loss'] += float(branch_loss.detach())
        if spatial_active:
            totals['spatial_kd_loss'] += float(spatial_loss.detach())
            totals['effective_spatial_kd_weight'] += spatial_weight
        totals['minority_boundary_loss'] += float(boundary_loss.detach())
        totals['eac_loss'] += float(eac_loss.detach())
        totals['supcon_loss'] += float(supcon_loss.detach())
        totals['bcl_loss'] += float(bcl_loss.detach())
        totals['proco_loss'] += float(proco_loss.detach())
        totals['minority_contrastive_loss'] += float(
            minority_contrastive.detach()
        )
        totals['balpoe_loss'] += float(expert_loss.detach())
        totals['hierarchy_coarse_loss'] += float(
            hierarchy_coarse_loss.detach()
        )
        totals['hierarchy_subtype_loss'] += float(
            hierarchy_subtype_loss.detach()
        )
        totals['rac_loss'] += float(rac_loss.detach())
        if mask_components is not None:
            for name, value in mask_components.items():
                totals[name] += float(value.detach())

        group_start = (
            batch_index // args.gradient_accumulation_steps
        ) * args.gradient_accumulation_steps
        group_size = min(
            args.gradient_accumulation_steps,
            len(train_loader) - group_start,
        )
        backward_loss = loss / group_size
        if scaler is not None:
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()

        should_step = (
            (batch_index + 1) % args.gradient_accumulation_steps == 0
            or batch_index + 1 == len(train_loader)
        )
        if should_step:
            optimizer_attempts += 1
            if scaler is not None:
                scaler.unscale_(optimizer)
            gradient_norm = clip_model_gradients(student, args.grad_clip)
            optional_parameters = []
            if supcon_head is not None:
                optional_parameters.extend(supcon_head.parameters())
            if bcl_head is not None:
                optional_parameters.extend(bcl_head.parameters())
            if proco_head is not None:
                optional_parameters.extend(proco_head.parameters())
            if optional_parameters:
                optional_gradient_norm = torch.nn.utils.clip_grad_norm_(
                    optional_parameters, args.grad_clip
                )
                gradient_norm = torch.sqrt(
                    gradient_norm.float().square()
                    + optional_gradient_norm.float().square()
                )
            gradient_norm_value = float(gradient_norm.detach().cpu())
            finite_gradient = math.isfinite(gradient_norm_value)
            if finite_gradient:
                gradient_norms.append(gradient_norm_value)
            elif scaler is None:
                raise FloatingPointError('non-finite gradient norm')
            else:
                amp_overflow_steps += 1

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if finite_gradient:
                optimizer_steps += 1
                if ema is not None:
                    ema.update(student)
                if args.lr_scheduler == 'one_cycle':
                    scheduler.step()

        predictions = logits.argmax(dim=1)
        if mixed:
            total_correct += (
                lam * predictions.eq(labels_a).sum().item()
                + (1.0 - lam) * predictions.eq(labels_b).sum().item()
            )
        else:
            total_correct += predictions.eq(labels).sum().item()
        total_samples += labels.numel()

    if optimizer_attempts and optimizer_steps == 0:
        raise FloatingPointError('all optimizer steps overflowed')
    batches = max(1, len(train_loader))
    metrics = {
        **{key: value / batches for key, value in totals.items()},
        'accuracy': 100.0 * total_correct / max(1, total_samples),
        'optimizer_steps': optimizer_steps,
        'optimizer_attempts': optimizer_attempts,
        'mean_gradient_norm': float(np.mean(gradient_norms)) if gradient_norms else 0.0,
        'max_gradient_norm': max(gradient_norms, default=0.0),
        'amp_overflow_steps': amp_overflow_steps,
        'effective_mixup_prob': effective_mixup_prob,
        'effective_cutmix_prob': effective_cutmix_prob,
        'effective_mixup_alpha': effective_mixup_alpha,
        'effective_cutmix_alpha': effective_cutmix_alpha,
    }
    if args.mask_mode not in SEMANTIC_MASK_MODES:
        for name in (
            'mask_soft_ce', 'mask_dice_loss',
            'mask_ebst_consistency', 'mask_flip_loss',
            'mask_fusion_strength', 'mask_effective_ce_weight',
            'mask_effective_dice_weight',
            'mask_effective_consistency_weight',
        ):
            metrics.pop(name)
    if supcon_head is None:
        metrics.pop('supcon_loss')
    if bcl_head is None:
        metrics.pop('bcl_loss')
    if proco_head is None:
        metrics.pop('proco_loss')
    return metrics


def append_distillation_record(path, epoch, train_metrics, val_metrics):
    record = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'epoch': epoch,
        'total_loss': train_metrics['loss'],
        'hard_label_loss': train_metrics['hard_loss'],
        'logit_kd_loss': train_metrics['logit_kd_loss'],
        'branch_kd_loss': train_metrics['branch_kd_loss'],
        'minority_boundary_loss': train_metrics.get(
            'minority_boundary_loss', 0.0
        ),
        'supcon_loss': train_metrics.get('supcon_loss', 0.0),
        'bcl_loss': train_metrics.get('bcl_loss', 0.0),
        'proco_loss': train_metrics.get('proco_loss', 0.0),
        'minority_contrastive_loss': train_metrics.get(
            'minority_contrastive_loss', 0.0
        ),
        'balpoe_loss': train_metrics.get('balpoe_loss', 0.0),
        'hierarchy_coarse_loss': train_metrics.get(
            'hierarchy_coarse_loss', 0.0
        ),
        'hierarchy_subtype_loss': train_metrics.get(
            'hierarchy_subtype_loss', 0.0
        ),
        'rac_loss': train_metrics.get('rac_loss', 0.0),
        'train_accuracy': train_metrics['accuracy'],
        'val_accuracy': val_metrics['accuracy'],
        'val_mean_class_accuracy': val_metrics['mean_class_acc'],
        'val_macro_f1': val_metrics['macro_f1'],
        'mask_v3_token_aux': train_metrics.get('mask_v3_token_aux', 0.0),
        'mask_v3_token_consistency': train_metrics.get(
            'mask_v3_token_consistency', 0.0
        ),
        'mask_v3_local_loss': train_metrics.get('mask_v3_local_loss', 0.0),
        'mask_v3_reconstruction': train_metrics.get(
            'mask_v3_reconstruction', 0.0
        ),
        'mask_v3_diversity': train_metrics.get('mask_v3_diversity', 0.0),
        'valence_classification_loss': train_metrics.get(
            'valence_classification_loss', 0.0
        ),
        'valence_consistency_loss': train_metrics.get(
            'valence_consistency_loss', 0.0
        ),
        'valence_area_loss': train_metrics.get('valence_area_loss', 0.0),
        'valence_accuracy': val_metrics.get('valence_accuracy', 0.0),
        'valence_positive_accuracy': val_metrics.get(
            'valence_positive_accuracy', 0.0
        ),
        'valence_negative_accuracy': val_metrics.get(
            'valence_negative_accuracy', 0.0
        ),
        'valence_response_area': val_metrics.get('valence_response_area', 0.0),
        'valence_area_relative_deviation': val_metrics.get(
            'valence_area_relative_deviation', 0.0
        ),
    }
    write_header = not path.exists() or path.stat().st_size == 0
    if 'spatial_kd_loss' in train_metrics:
        record['spatial_kd_loss'] = train_metrics['spatial_kd_loss']
        record['effective_spatial_kd_weight'] = train_metrics['effective_spatial_kd_weight']
    with path.open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record))
        if write_header:
            writer.writeheader()
        writer.writerow(record)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=str, default=str(PROJECT_ROOT / 'data' / 'RAF-DB'))
    parser.add_argument(
        '--dataset',
        choices=['rafdb', 'affectnet', 'affectnet8', 'ferplus'],
        default='rafdb',
    )
    parser.add_argument(
        '--affectnet-root', type=str,
        default='data/AffectNet',
    )
    parser.add_argument(
        '--ferplus-root', type=str,
        default='data/FERPlus',
        help='FERPlus root containing processed/{train,val,test} '
             'ImageFolder splits (a separate FERPlus training data preparation step)',
    )
    parser.add_argument(
        '--teacher-mode', choices=['poster', 'self', 'none'], default='poster',
        help='self mode loads a frozen same-architecture teacher from a '
             'previous run (for strictly matched Self-KD baselines); none '
             'runs supervised-only training without any teacher (all KD '
             'weights must be zero)',
    )
    parser.add_argument('--self-teacher-run', type=str)
    parser.add_argument('--self-teacher-checkpoint', type=str)
    parser.add_argument('--teacher-checkpoint', type=str)
    parser.add_argument('--poster-root', type=str, default=str(PROJECT_ROOT / 'third_party' / 'POSTER_V2'))
    parser.add_argument('--poster-ir-weight', type=str)
    parser.add_argument('--poster-landmark-weight', type=str)
    parser.add_argument('--teacher-min-accuracy', type=float, default=0.0)

    parser.add_argument(
        '--model-size',
        choices=[
            'base', 'deep_s', 'deep_b', 'deep_l',
            'mobilenet_v3_small_baseline', 'mobilenet_v3_small_mfer',
            'mobilenet_v3_large_baseline', 'mobilenet_v3_large_mfer',
            'timm_efficientformerv2_s0', 'timm_fastvit_t8',
            'timm_mobilenetv4_conv_small', 'timm_starnet_s1',
            'timm_starnet_s2', 'timm_starnet_s3',
        ],
        default='deep_b',
    )
    parser.add_argument(
        '--pretrained-backbone', choices=['imagenet', 'none'], default=None,
    )
    parser.add_argument('--freeze-backbone-epochs', type=int, default=5)
    parser.add_argument('--backbone-lr-multiplier', type=float, default=0.1)
    parser.add_argument('--max-model-parameters', type=int, default=5_000_000)
    parser.add_argument('--num-classes', type=int, default=7)
    parser.add_argument('--dropout', type=float, default=0.4)
    parser.add_argument('--drop-path-rate', type=float, default=0.2)
    parser.add_argument('--no-ds-attention', action='store_true')
    parser.add_argument(
        '--mrffi-mode', choices=['none', 'local', 'wavelet'], default='none',
    )
    parser.add_argument(
        '--mrffi-stages', choices=['last', 'all'], default='last',
    )
    parser.add_argument('--use-eac', action='store_true')
    parser.add_argument('--eac-weight', type=float, default=5.0)
    parser.add_argument(
        '--mask-mode',
        choices=['none', 'semantic', 'semantic_v3', 'semantic_v4'],
        default='none',
    )
    parser.add_argument('--mask-cache-dir', type=str)
    parser.add_argument('--mask-ce-weight', type=float, default=0.10)
    parser.add_argument('--mask-dice-weight', type=float, default=0.10)
    parser.add_argument('--mask-consistency-weight', type=float, default=0.05)
    parser.add_argument('--mask-flip-weight', type=float, default=0.05)
    parser.add_argument('--mask-ebst-prob', type=float, default=0.50)
    parser.add_argument(
        '--mask-fusion-mode',
        choices=['gate', 'region_pool', 'hybrid'],
        default='gate',
    )
    parser.add_argument(
        '--mask-gate-mode', choices=['on', 'off'], default='on',
        help='keep Mask supervision active while optionally disabling fusion',
    )
    parser.add_argument(
        '--mask-gradient-mode',
        choices=['joint', 'isolated'],
        default='joint',
    )
    parser.add_argument(
        '--mask-region-dims',
        type=parse_mask_region_dims,
        default=(48, 48, 48),
    )
    parser.add_argument('--mask-warmup-epochs', type=int, default=20)
    parser.add_argument('--mask-ramp-epochs', type=int, default=40)
    parser.add_argument(
        '--mask-schedule', choices=['legacy', 'stable300'], default='legacy',
    )
    parser.add_argument(
        '--mask-v3-mode',
        choices=['token_only', 'local_lam', 'residual', 'token_local', 'full'],
        default='full',
    )
    parser.add_argument('--mask-v3-token-dim', type=int, default=192)
    parser.add_argument('--mask-v3-heads', type=int, default=4)
    parser.add_argument('--mask-v3-local-width', type=int, default=176)
    parser.add_argument('--mask-v3-residual-width', type=int, default=224)
    parser.add_argument(
        '--mask-v3-region-dims', type=parse_mask_region_dims,
        default=(96, 128, 192),
    )
    parser.add_argument('--mask-v3-token-dropout', type=float, default=0.25)
    parser.add_argument('--mask-v3-token-aux-weight', type=float, default=0.10)
    parser.add_argument('--mask-v3-consistency-weight', type=float, default=0.05)
    parser.add_argument('--mask-v3-local-weight', type=float, default=0.10)
    parser.add_argument(
        '--mask-v3-reconstruction-weight', type=float, default=0.05
    )
    parser.add_argument('--mask-v3-diversity-weight', type=float, default=0.0)
    parser.add_argument('--valence-loss-weight', type=float, default=0.10)
    parser.add_argument('--valence-consistency-weight', type=float, default=0.05)
    parser.add_argument('--valence-area-weight', type=float, default=0.02)
    parser.add_argument('--valence-topk-ratio', type=float, default=0.25)
    parser.add_argument('--valence-margin', type=float, default=0.20)
    parser.add_argument('--valence-minority-weight-fear', type=float, default=2.0)
    parser.add_argument('--valence-minority-weight-disgust', type=float, default=1.5)
    parser.add_argument(
        '--valence-schedule', choices=['legacy', 'stable300'], default='legacy'
    )
    parser.add_argument(
        '--valence-gate-mode', choices=['none', 'equal', 'mouth'], default='mouth'
    )
    parser.add_argument('--use-msc', dest='use_msc', action='store_true')
    parser.add_argument('--no-msc', dest='use_msc', action='store_false')
    parser.set_defaults(use_msc=True)
    parser.add_argument('--aux-loss-weight', type=float, default=0.2)

    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--cat-kd', action='store_true',
                        help='enable CAT-KD: confidence-aware per-sample '
                             'temperature and distillation weight')
    parser.add_argument('--cat-kd-min-weight', type=float, default=0.1,
                        help='CAT-KD distillation weight multiplier at zero '
                             'teacher confidence (1.0 at full confidence)')
    parser.add_argument('--cat-kd-temp-scale', type=float, default=2.0,
                        help='CAT-KD temperature multiplier at zero teacher '
                             'confidence (1.0 at full confidence)')
    parser.add_argument('--tail-kd-gamma', type=float, default=0.0,
                        help='Tail-KD: weight teacher soft-label classes by '
                             '(n_max/n_c)^gamma; 0 disables (baseline KD)')
    parser.add_argument(
        '--logit-kd-mode',
        choices=['standard', 'dkd', 'refined', 'bounded_target',
                 'bounded_target_dkd'], default='standard',
        help='label-conditioned KD; uses both MixCut labels and keeps '
             'ordinary branch KD; mutually exclusive with global Tail-KD',
    )
    parser.add_argument('--dkd-alpha', type=float, default=1.0)
    parser.add_argument('--dkd-beta', type=float, default=1.0)
    parser.add_argument('--target-kd-gamma', type=float, default=0.5)
    parser.add_argument('--target-kd-max-shift', type=float, default=0.10,
                        help='maximum increase of softened GT probability')
    parser.add_argument('--target-kd-tail-ratio', type=float, default=0.20,
                        help='correct only classes with n_c < ratio*n_max')
    parser.add_argument('--spatial-kd-mode', choices=['none', 'global_relation', 'facial_relation'],
                        default='none', help='optional same-image POSTER spatial cosine relation transfer')
    parser.add_argument('--spatial-kd-weight', type=float, default=0.0)
    parser.add_argument('--spatial-kd-warmup-epochs', type=int, default=5)
    parser.add_argument('--hard-label-weight', type=float, default=0.4)
    parser.add_argument('--logit-kd-weight', type=float, default=0.5)
    parser.add_argument('--branch-kd-weight', type=float, default=0.1)
    parser.add_argument('--label-smoothing', type=float, default=0.05)

    parser.add_argument(
        '--classification-loss',
        choices=['cross_entropy', 'focal', 'balanced_softmax',
                 'logit_adjustment', 'ldam'],
        default='cross_entropy',
    )
    parser.add_argument('--focal-gamma', type=float, default=2.0)
    parser.add_argument('--logit-adjustment-tau', type=float, default=1.0)
    parser.add_argument('--ldam-max-margin', type=float, default=0.5)
    parser.add_argument('--ldam-scale', type=float, default=30.0)
    parser.add_argument(
        '--kd-prior-mode', choices=['none', 'balanced'], default='none'
    )
    parser.add_argument('--kd-prior-tau', type=float, default=0.5)
    parser.add_argument('--rsl-alpha', type=float, default=0.0)
    parser.add_argument('--rsl-beta', type=float, default=0.9999)
    parser.add_argument('--rac-weight', type=float, default=0.0)
    parser.add_argument('--rac-beta', type=float, default=0.9999)
    parser.add_argument(
        '--expert-mode', choices=['none', 'balpoe'], default='none'
    )
    parser.add_argument('--expert-tau-list', type=str, default='0.0,0.5,1.0')
    parser.add_argument('--expert-loss-weight', type=float, default=0.20)
    parser.add_argument(
        '--hierarchy-mode', choices=['none', 'valence_negative'], default='none'
    )
    parser.add_argument('--hierarchy-coarse-weight', type=float, default=0.05)
    parser.add_argument('--hierarchy-subtype-weight', type=float, default=0.10)
    parser.add_argument('--bcl-weight', type=float, default=0.0)
    parser.add_argument('--bcl-temperature', type=float, default=0.07)
    parser.add_argument('--bcl-projection-dim', type=int, default=128)
    parser.add_argument('--proco-weight', type=float, default=0.0)
    parser.add_argument('--proco-temperature', type=float, default=0.07)
    parser.add_argument('--proco-projection-dim', type=int, default=128)
    parser.add_argument('--use-balanced-supcon', action='store_true')
    parser.add_argument('--supcon-dim', type=int, default=128)
    parser.add_argument('--supcon-temperature', type=float, default=0.1)
    parser.add_argument('--supcon-weight', type=float, default=0.05)
    parser.add_argument(
        '--minority-contrastive-weight', type=float, default=0.0,
        help='training-only contrastive feature loss anchored on Fear/Disgust',
    )
    parser.add_argument(
        '--minority-contrastive-temperature', type=float, default=0.1,
    )

    parser.add_argument(
        '--balance-method',
        choices=[
            'none', 'oversample', 'weighted_sampler', 'mixture_sampler',
            'class_aware_batch',
        ],
        default='none',
    )
    parser.add_argument('--balance-mix-ratio', type=float, default=0.25)
    parser.add_argument('--class-aware-fear-quota', type=int, default=2)
    parser.add_argument('--class-aware-disgust-quota', type=int, default=4)
    parser.add_argument('--minority-augmentation', action='store_true')
    parser.add_argument('--minority-same-class-mixup-alpha', type=float, default=0.2)
    parser.add_argument('--minority-same-class-mixup-prob', type=float, default=0.5)
    parser.add_argument(
        '--minority-kd-mode', choices=['none', 'gated'], default='none'
    )
    parser.add_argument('--minority-hard-label-weight', type=float, default=0.65)
    parser.add_argument('--minority-logit-kd-weight', type=float, default=0.25)
    parser.add_argument('--minority-branch-kd-weight', type=float, default=0.10)
    parser.add_argument('--boundary-loss-weight', type=float, default=0.0)
    parser.add_argument('--boundary-margin-fear', type=float, default=0.20)
    parser.add_argument('--boundary-margin-disgust', type=float, default=0.15)
    parser.add_argument('--adaptive-augment', action='store_true')
    parser.add_argument('--use-randaugment', action='store_true')
    parser.add_argument('--randaugment-n', type=int, default=2)
    parser.add_argument('--randaugment-m', type=int, default=9)
    parser.add_argument('--random-erasing-prob', type=float, default=0.0)
    parser.add_argument('--use-mixup', action='store_true')
    parser.add_argument('--mixup-alpha', type=float, default=0.2)
    parser.add_argument('--mixup-prob', type=float, default=0.0)
    parser.add_argument('--use-cutmix', action='store_true')
    parser.add_argument('--cutmix-alpha', type=float, default=1.0)
    parser.add_argument('--cutmix-prob', type=float, default=0.0)
    parser.add_argument('--progressive-mixcut', action='store_true')

    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--warmup-epochs', type=int, default=10)
    parser.add_argument('--swa-start-epoch', type=int, default=None,
                        help='enable SWA: average eval-model weights starting '
                             'from this 0-based epoch; disabled when omitted')
    parser.add_argument('--swa-lr', type=float, default=None,
                        help='constant learning rate during the SWA phase; '
                             'keeps the scheduled lr when omitted')
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--optimizer', choices=['adamw', 'adam', 'sgd', 'radam'], default='adamw')
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--max-lr', type=float, default=0.003)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--nesterov', action='store_true')
    parser.add_argument('--use-lookahead', action='store_true')
    parser.add_argument('--lookahead-k', type=int, default=5)
    parser.add_argument('--lookahead-alpha', type=float, default=0.5)
    parser.add_argument('--lr-scheduler', choices=['cosine', 'cosine_warm_restarts', 'one_cycle', 'reduce_on_plateau', 'polynomial', 'step'], default='one_cycle')
    parser.add_argument('--T_0', type=int, default=30)
    parser.add_argument('--T_mult', type=int, default=2)
    parser.add_argument('--plateau-factor', type=float, default=0.5)
    parser.add_argument('--plateau-patience', type=int, default=20)
    parser.add_argument('--poly-power', type=float, default=0.9)
    parser.add_argument('--step-size', type=int, default=100)
    parser.add_argument('--step-gamma', type=float, default=0.1)
    parser.add_argument('--grad-clip', type=float, default=1.0)

    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--split-manifest', type=str)
    parser.add_argument('--split-manifest-sha256', type=str)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument(
        '--selection-metric',
        choices=['accuracy', 'mean_class_acc', 'macro_f1', 'constrained_mca'],
        default='mean_class_acc',
    )
    parser.add_argument('--selection-accuracy-floor', type=float, default=None,
                        help='accuracy eligibility floor for constrained '
                             'selection; defaults to 85.7 for RAF-DB and '
                             '55.0 for AffectNet')
    parser.add_argument('--selection-reference-history', type=str,
                        help='baseline internal-validation epoch CSV; '
                             'enable fixed head-recall and tail-precision '
                             'guards before ranking eligible checkpoints')
    parser.add_argument('--selection-tail-recall-max-drop', type=float, default=None,
                        help='optional additional per-class Fear/Disgust recall drop limit, in pp')
    parser.add_argument('--use-amp', action='store_true', default=True)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--use-ema', action='store_true', default=True)
    parser.add_argument('--no-ema', action='store_true')
    parser.add_argument('--ema-decay', type=float, default=0.999)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.75)

    parser.add_argument('--health-check-interval', type=int, default=100)
    parser.add_argument('--health-window', type=int, default=20)
    parser.add_argument('--health-plateau-window', type=int, default=50)
    parser.add_argument('--health-min-mca', type=float, default=20.0)
    parser.add_argument('--health-min-macro-f1', type=float, default=15.0)
    parser.add_argument('--health-overfit-gap', type=float, default=18.0)
    parser.add_argument('--health-min-improvement', type=float, default=0.3)
    parser.add_argument('--health-max-parameter-abs', type=float, default=1e4)

    parser.add_argument('--save-dir', type=str, required=True)
    parser.add_argument('--exp-name', type=str, required=True)
    parser.add_argument('--resume', type=str)
    parser.add_argument('--init-from', type=str)
    args = parser.parse_args()

    poster_root = Path(args.poster_root)
    if not args.teacher_checkpoint:
        args.teacher_checkpoint = str(
            poster_root / 'checkpoint' / 'raf-db-model_best.pth'
        )
    if not args.poster_ir_weight:
        args.poster_ir_weight = str(poster_root / 'models' / 'ir50.pth')
    if not args.poster_landmark_weight:
        args.poster_landmark_weight = str(
            poster_root / 'models' / 'pretrain'
            / 'mobilefacenet_model_best.pth.tar'
        )
    missing_assets = [
        path for path in (
            args.teacher_checkpoint,
            args.poster_ir_weight,
            args.poster_landmark_weight,
        ) if not Path(path).is_file()
    ]
    if missing_assets and args.teacher_mode == 'poster':
        parser.error(
            'POSTER++ teacher assets not found: '
            + ', '.join(missing_assets)
        )
    if args.teacher_mode == 'self' and not args.self_teacher_run:
        parser.error('--teacher-mode self requires --self-teacher-run')
    if args.teacher_mode == 'none' and (
        args.logit_kd_weight > 0
        or args.branch_kd_weight > 0
        or args.cat_kd
        or args.tail_kd_gamma > 0
        or args.logit_kd_mode != 'standard'
    ):
        parser.error(
            '--teacher-mode none requires --logit-kd-weight 0 '
            '--branch-kd-weight 0 and no CAT-KD/Tail-KD'
        )
    if args.dataset == 'ferplus':
        if args.mask_mode != 'none':
            parser.error('semantic masking is not supported for FERPlus')
        if args.teacher_mode != 'none':
            parser.error(
                'FERPlus currently supports supervised-only training '
                '(use --teacher-mode none); no released POSTER teacher exists'
            )
        processed_root = Path(args.ferplus_root) / 'processed'
        if not (processed_root / 'train').is_dir():
            parser.error(
                'FERPlus splits not found: run a separate FERPlus training data preparation step '
                f'(expected {processed_root}/train)'
            )
    if args.dataset == 'affectnet8':
        if args.teacher_mode != 'none':
            parser.error(
                'AffectNet-8 has no released POSTER teacher on this machine; '
                'use --teacher-mode none (supervised-only)'
            )
        if int(args.num_classes) != 8:
            parser.error('--dataset affectnet8 requires --num-classes 8')
    if args.dataset == 'affectnet' and int(args.num_classes) != 7:
        parser.error('--dataset affectnet requires --num-classes 7')
    if args.dataset in ('affectnet', 'affectnet8'):
        if args.mask_mode != 'none':
            parser.error('semantic masking is not supported for AffectNet')
        if not (Path(args.affectnet_root) / 'labels' / 'training.csv').is_file():
            parser.error(
                'AffectNet labels missing: extract '
                'Manually_Annotated_file_lists.zip into <affectnet-root>/labels'
            )
    if not math.isclose(
        args.hard_label_weight + args.logit_kd_weight + args.branch_kd_weight,
        1.0,
        abs_tol=1e-6,
    ):
        parser.error('distillation weights must sum to 1.0')
    if args.temperature <= 0:
        parser.error('--temperature must be positive')
    if not math.isfinite(args.spatial_kd_weight) or args.spatial_kd_weight < 0 or args.spatial_kd_warmup_epochs < 0:
        parser.error('spatial KD weight/warmup must be finite and non-negative')
    if args.spatial_kd_mode == 'none' and args.spatial_kd_weight > 0:
        parser.error('positive spatial KD weight requires a spatial mode')
    if args.spatial_kd_mode != 'none' and args.spatial_kd_weight > 0 and (
            args.teacher_mode != 'poster' or args.dataset not in ('rafdb', 'affectnet')
            or args.logit_kd_mode != 'standard' or args.cat_kd or args.tail_kd_gamma > 0
            or args.kd_prior_mode != 'none' or args.minority_kd_mode != 'none'
            or args.mask_mode != 'none'):
        parser.error('spatial KD must be tested separately with ordinary POSTER KD on RAF/AffectNet7')
    if args.selection_tail_recall_max_drop is not None and (
            not math.isfinite(args.selection_tail_recall_max_drop)
            or args.selection_tail_recall_max_drop < 0 or not args.selection_reference_history):
        parser.error('per-tail recall guard requires a baseline history and a finite non-negative limit')
    if args.logit_kd_mode != 'standard' and (
        args.cat_kd or args.tail_kd_gamma > 0
        or args.kd_prior_mode != 'none' or args.minority_kd_mode != 'none'
    ):
        parser.error('label-conditioned KD must be tested separately from '
                     'CAT-KD, global Tail-KD, prior correction and gated-KD')
    if args.dkd_alpha < 0 or args.dkd_beta < 0:
        parser.error('DKD component weights must be non-negative')
    if args.target_kd_gamma < 0:
        parser.error('--target-kd-gamma must be non-negative')
    if not 0.0 <= args.target_kd_max_shift < 1.0:
        parser.error('--target-kd-max-shift must be in [0, 1)')
    if not 0.0 < args.target_kd_tail_ratio <= 1.0:
        parser.error('--target-kd-tail-ratio must be in (0, 1]')
    if args.cat_kd and args.tail_kd_gamma > 0:
        parser.error('--cat-kd and --tail-kd-gamma are mutually exclusive')
    if args.tail_kd_gamma < 0:
        parser.error('--tail-kd-gamma must be non-negative')
    if args.kd_prior_tau < 0:
        parser.error('--kd-prior-tau must be non-negative')
    if not 0.0 <= args.rsl_alpha < 1.0:
        parser.error('--rsl-alpha must be in [0, 1)')
    if not 0.0 <= args.rsl_beta < 1.0:
        parser.error('--rsl-beta must be in [0, 1)')
    if args.rac_weight < 0 or not 0.0 <= args.rac_beta < 1.0:
        parser.error('RAC weight must be non-negative and beta in [0, 1)')
    if args.expert_loss_weight < 0:
        parser.error('--expert-loss-weight must be non-negative')
    try:
        expert_taus = tuple(
            float(item.strip()) for item in args.expert_tau_list.split(',')
            if item.strip()
        )
    except ValueError as exc:
        parser.error(f'invalid --expert-tau-list: {exc}')
    if not expert_taus or any(value < 0 for value in expert_taus):
        parser.error('--expert-tau-list must contain non-negative floats')
    args.expert_tau_list = expert_taus
    if args.hierarchy_coarse_weight < 0 or args.hierarchy_subtype_weight < 0:
        parser.error('hierarchy loss weights must be non-negative')
    if args.bcl_weight < 0 or args.bcl_temperature <= 0 or args.bcl_projection_dim < 1:
        parser.error('BCL settings are invalid')
    if args.bcl_weight > 0.0 and (args.use_mixup or args.use_cutmix):
        parser.error('BCL phase requires clean/two-view batches; disable MixUp/CutMix')
    if (
        args.proco_weight < 0 or args.proco_temperature <= 0
        or args.proco_projection_dim < 1
    ):
        parser.error('ProCo-lite settings are invalid')
    if args.proco_weight > 0.0 and (args.use_mixup or args.use_cutmix):
        parser.error(
            'ProCo-lite phase requires clean/two-view batches; disable MixUp/CutMix'
        )
    if args.proco_weight > 0.0 and args.bcl_weight > 0.0:
        parser.error('BCL and ProCo-lite are separate ablations')
    if args.rsl_alpha > 0.0 and args.minority_kd_mode == 'gated':
        parser.error('RSL and minority gated-KD are separate ablations')
    if args.logit_adjustment_tau < 0:
        parser.error('--logit-adjustment-tau must be non-negative')
    if args.focal_gamma < 0:
        parser.error('--focal-gamma must be non-negative')
    if args.ldam_max_margin <= 0 or args.ldam_scale <= 0:
        parser.error('LDAM margin and scale must be positive')
    if args.supcon_dim < 1 or args.supcon_temperature <= 0:
        parser.error('SupCon dimension and temperature must be positive')
    if args.supcon_weight < 0:
        parser.error('--supcon-weight must be non-negative')
    if (
        args.minority_contrastive_weight < 0
        or args.minority_contrastive_temperature <= 0
    ):
        parser.error('minority contrastive settings are invalid')
    if args.selection_accuracy_floor is None:
        # Dataset-aware default: the RAF-DB floor reflects its internal-val
        # accuracy scale and must not be reused for AffectNet, where the
        # same floor would push every selection score below zero.
        args.selection_accuracy_floor = (
            55.0 if args.dataset == 'affectnet'
            else (50.0 if args.dataset == 'affectnet8'
                  else (80.0 if args.dataset == 'ferplus' else 85.7))
        )
    if not 0.0 <= args.selection_accuracy_floor <= 100.0:
        parser.error('--selection-accuracy-floor must be in [0, 100]')
    args.selection_reference = None
    if args.selection_reference_history:
        if args.num_classes != 7 or args.selection_metric != 'constrained_mca':
            parser.error('head-retention selection requires seven classes '
                         'and --selection-metric constrained_mca')
        try:
            args.selection_reference = selection_reference_from_history(
                args.selection_reference_history, args.selection_accuracy_floor
            )
        except (ValueError, OSError, KeyError) as error:
            parser.error(f'invalid selection reference: {error}')
    if not 0.0 <= args.balance_mix_ratio <= 1.0:
        parser.error('--balance-mix-ratio must be in [0, 1]')
    if args.class_aware_fear_quota < 0 or args.class_aware_disgust_quota < 0:
        parser.error('class-aware quotas must be non-negative')
    if (args.balance_method == 'class_aware_batch'
            and args.class_aware_fear_quota + args.class_aware_disgust_quota > args.batch_size):
        parser.error('class-aware quotas exceed batch size')
    if args.minority_same_class_mixup_alpha <= 0:
        parser.error('--minority-same-class-mixup-alpha must be positive')
    if not 0.0 <= args.minority_same_class_mixup_prob <= 1.0:
        parser.error('--minority-same-class-mixup-prob must be in [0, 1]')
    if args.minority_kd_mode == 'gated':
        if any(value < 0 for value in (
            args.minority_hard_label_weight,
            args.minority_logit_kd_weight,
            args.minority_branch_kd_weight,
        )):
            parser.error('minority KD weights must be non-negative')
        if not math.isclose(
            args.minority_hard_label_weight
            + args.minority_logit_kd_weight
            + args.minority_branch_kd_weight,
            1.0, abs_tol=1e-6,
        ):
            parser.error('minority KD weights must sum to 1.0')
    if args.boundary_loss_weight < 0 or args.boundary_margin_fear < 0 or args.boundary_margin_disgust < 0:
        parser.error('boundary loss weights and margins must be non-negative')
    if args.freeze_backbone_epochs < 0:
        parser.error('--freeze-backbone-epochs must be non-negative')
    if not 0.0 < args.backbone_lr_multiplier <= 1.0:
        parser.error('--backbone-lr-multiplier must be in (0, 1]')
    if args.max_model_parameters < 1:
        parser.error('--max-model-parameters must be positive')
    if args.eac_weight < 0:
        parser.error('--eac-weight must be non-negative')
    if (
        args.mask_mode == 'semantic'
        and args.model_size not in {
            'timm_starnet_s1', 'timm_starnet_s2', 'timm_starnet_s3'
        }
    ):
        parser.error('semantic masking requires timm_starnet_s1, s2, or s3')
    if (
        args.mask_mode in {'semantic_v3', 'semantic_v4'}
        and args.model_size != 'timm_starnet_s1'
    ):
        parser.error(f'{args.mask_mode} currently requires timm_starnet_s1')
    if (
        (args.rac_weight > 0.0 or args.expert_mode != 'none'
         or args.hierarchy_mode != 'none' or args.bcl_weight > 0.0
         or args.proco_weight > 0.0)
        and args.model_size != 'timm_starnet_s1'
    ):
        parser.error('TailFER-V5 modules currently require timm_starnet_s1')
    if args.mask_mode in SEMANTIC_MASK_MODES and not args.mask_cache_dir:
        parser.error('--mask-cache-dir is required for semantic masking')
    if args.mask_gate_mode == 'off' and args.mask_mode == 'none':
        parser.error('--mask-gate-mode off requires a semantic mask mode')
    if not args.use_msc and (
        args.use_eac or args.rac_weight > 0.0
        or args.expert_mode != 'none' or args.hierarchy_mode != 'none'
    ):
        parser.error('EAC, RAC, BalPoE, and hierarchy heads require MSC')
    if any(weight < 0 for weight in (
        args.mask_ce_weight, args.mask_dice_weight,
        args.mask_consistency_weight, args.mask_flip_weight,
    )):
        parser.error('semantic mask loss weights must be non-negative')
    if not 0.0 <= args.mask_ebst_prob <= 1.0:
        parser.error('--mask-ebst-prob must be in [0, 1]')
    if not 0.0 <= args.mask_v3_token_dropout <= 1.0:
        parser.error('--mask-v3-token-dropout must be in [0, 1]')
    if any(weight < 0 for weight in (
        args.mask_v3_token_aux_weight, args.mask_v3_consistency_weight,
        args.mask_v3_local_weight, args.mask_v3_reconstruction_weight,
        args.mask_v3_diversity_weight,
    )):
        parser.error('Mask-V3 loss weights must be non-negative')
    if args.mask_mode == 'semantic_v3':
        if args.max_model_parameters > 4_000_000:
            parser.error('Mask-V3 requires --max-model-parameters <= 4000000')
        if args.mask_v3_token_dim % args.mask_v3_heads != 0:
            parser.error('Mask-V3 token dim must divide the number of heads')
        if args.mask_v3_local_width % 8 != 0:
            parser.error('Mask-V3 local width must be divisible by eight')
    if args.mask_warmup_epochs < 0 or args.mask_ramp_epochs < 1:
        parser.error('mask warmup must be non-negative and ramp positive')
    if (
        args.mask_mode in SEMANTIC_MASK_MODES
        and args.mask_warmup_epochs + args.mask_ramp_epochs > args.epochs
    ):
        parser.error('mask warmup and ramp exceed the training duration')
    if not 0.0 < args.valence_topk_ratio <= 1.0:
        parser.error('--valence-topk-ratio must be in (0, 1]')
    if any(weight < 0 for weight in (
        args.valence_loss_weight, args.valence_consistency_weight,
        args.valence_area_weight, args.valence_margin,
        args.valence_minority_weight_fear,
        args.valence_minority_weight_disgust,
    )):
        parser.error('Mask-V4 valence weights and margin must be non-negative')
    if args.mask_mode != 'semantic_v4' and args.init_from:
        parser.error('--init-from requires --mask-mode semantic_v4')
    if args.init_from and args.resume:
        parser.error('--init-from and --resume are mutually exclusive')
    if args.use_eac and args.model_size != 'timm_starnet_s1':
        parser.error('EAC distillation currently requires timm_starnet_s1')
    if args.gradient_accumulation_steps < 1:
        parser.error('--gradient-accumulation-steps must be positive')
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error('--epochs, --batch-size and --patience must be positive')
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error('--warmup-epochs must be in [0, epochs)')
    if not 0.0 < args.val_ratio < 1.0:
        parser.error('--val-ratio must be in (0, 1)')
    if args.num_workers < 0:
        parser.error('--num-workers must be non-negative')
    if not 0.0 < args.cuda_memory_fraction <= 0.80:
        parser.error('--cuda-memory-fraction must be in (0, 0.80]')
    if args.max_lr < args.lr:
        parser.error('--max-lr must be >= --lr')
    args.use_amp = args.use_amp and not args.no_amp
    args.use_ema = args.use_ema and not args.no_ema
    args.use_ds_attention = not args.no_ds_attention
    if args.model_size.startswith('timm_'):
        args.use_ds_attention = False
    args.mixup_prob = args.mixup_prob if args.use_mixup else 0.0
    args.cutmix_prob = args.cutmix_prob if args.use_cutmix else 0.0
    if args.rsl_alpha > 0.0:
        # RSL already supplies the off-diagonal mass; ordinary smoothing would
        # silently change the approved target distribution.
        args.label_smoothing = 0.0
    if args.progressive_mixcut and not (args.use_mixup or args.use_cutmix):
        parser.error('--progressive-mixcut requires MixUp or CutMix')
    if args.use_balanced_supcon and (args.use_mixup or args.use_cutmix):
        parser.error('Balanced SupCon requires hard labels; disable MixUp/CutMix')
    probability = args.mixup_prob + args.cutmix_prob
    if probability > 1.0:
        args.mixup_prob /= probability
        args.cutmix_prob /= probability
    is_external_backbone = (
        args.model_size.startswith('mobilenet_v3_')
        or args.model_size.startswith('timm_')
    )
    if args.pretrained_backbone is None:
        args.pretrained_backbone = (
            'imagenet' if is_external_backbone else 'none'
        )
    if not is_external_backbone and args.pretrained_backbone != 'none':
        parser.error(
            '--pretrained-backbone imagenet requires MobileNetV3 or timm_*'
        )
    args.initialization = (
        'imagenet' if args.pretrained_backbone == 'imagenet' else 'random'
    )
    if args.init_from:
        args.initialization = 'parent_checkpoint'
    elif args.resume:
        args.initialization = 'resume_checkpoint'
    args.external_pretraining = args.pretrained_backbone == 'imagenet'
    args.distillation = args.teacher_mode != 'none'
    args.effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    return args


def build_student_for_run(args, device):
    """Keep student initialization independent of teacher construction."""
    seed_everything(args.seed, args.deterministic)
    return create_model_from_config(args).to(device)


def _run_training(args):
    configure_cuda_memory_limit(args)
    seed_everything(args.seed, args.deterministic)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.use_amp = bool(args.use_amp and device.type == 'cuda')
    logger = ExperimentLogger(args.save_dir, args.exp_name)

    if args.dataset in ('affectnet', 'affectnet8'):
        (
            train_loader, train_dataset, val_loader, val_dataset,
        ) = build_affectnet_loaders(args)
    elif args.dataset == 'ferplus':
        (
            train_loader, train_dataset, val_loader, val_dataset,
        ) = build_ferplus_loaders(args)
    else:
        train_loader, train_dataset = get_balanced_dataloader(
            args.data_dir,
            phase='train',
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            balance_method=args.balance_method,
            use_randaug=args.use_randaugment,
            randaugment_n=args.randaugment_n,
            randaugment_m=args.randaugment_m,
            random_erasing_prob=args.random_erasing_prob,
            adaptive_augment=args.adaptive_augment,
            val_ratio=args.val_ratio,
            split_seed=args.split_seed,
            mask_cache_dir=(
                args.mask_cache_dir
                if args.mask_mode in SEMANTIC_MASK_MODES else None
            ),
            balance_mix_ratio=args.balance_mix_ratio,
            minority_augmentation=args.minority_augmentation,
            class_aware_fear_quota=args.class_aware_fear_quota,
            class_aware_disgust_quota=args.class_aware_disgust_quota,
            split_manifest=args.split_manifest,
            split_manifest_sha256=args.split_manifest_sha256,
        )
        val_loader, val_dataset = get_balanced_dataloader(
            args.data_dir,
            phase='val',
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            balance_method='none',
            adaptive_augment=False,
            val_ratio=args.val_ratio,
            split_seed=args.split_seed,
            mask_cache_dir=(
                args.mask_cache_dir
                if args.mask_mode in SEMANTIC_MASK_MODES else None
            ),
            balance_mix_ratio=args.balance_mix_ratio,
            split_manifest=args.split_manifest,
            split_manifest_sha256=args.split_manifest_sha256,
        )
    if args.dataset == 'rafdb':
        record_raf_partition(args, train_dataset, val_dataset, logger.save_dir)
    if args.mask_mode in SEMANTIC_MASK_MODES:
        manifest = train_dataset.mask_manifest
        args.mask_cache_dir = str(Path(args.mask_cache_dir).resolve())
        args.mask_cache_provenance = {
            'format_version': manifest.get('format_version'),
            'protocol': manifest.get('protocol'),
            'source_prefix': manifest.get('source_prefix'),
            'source_samples': manifest.get('source_samples'),
            'generated_masks': manifest.get('generated_masks'),
            'official_test_processed': manifest.get(
                'official_test_processed'
            ),
            'teacher': manifest.get('teacher'),
            'confidence_threshold': manifest.get('confidence_threshold'),
            'ignore_index': manifest.get('ignore_index'),
            'class_mapping': manifest.get('class_mapping'),
            'class_pixel_counts': manifest.get('class_pixel_counts'),
            'ignored_fraction': manifest.get('ignored_fraction'),
            'anomaly_count': manifest.get('anomaly_count'),
        }

    if args.teacher_mode == 'self':
        teacher, provenance = build_self_teacher(args, device)
    elif args.teacher_mode == 'none':
        teacher = None
        provenance = {
            'mode': 'none',
            'note': 'supervised-only training; no teacher distillation',
        }
        logger.log('teacher=none: supervised-only training (no distillation)')
    else:
        teacher, provenance, _teacher_config = build_poster_teacher(
            args, device
        )
        if args.dataset == 'affectnet':
            teacher = TeacherLabelPermute(
                teacher, affectnet_to_project_permutation()
            ).to(device)
            provenance = dict(
                provenance,
                label_order='affectnet_native_permuted_to_project',
                teacher_dataset='affectnet-7',
            )
    if teacher is not None:
        freeze_teacher(teacher)
        teacher_metrics = evaluate_teacher(
            teacher,
            val_loader,
            device,
            args.num_classes,
        )
        logger.log(
            f"teacher=poster val_acc={teacher_metrics['accuracy']:.2f} "
            f"val_mca={teacher_metrics['mean_class_acc']:.2f}"
        )
        if teacher_metrics['accuracy'] < args.teacher_min_accuracy:
            raise RuntimeError(
                f"teacher validation accuracy {teacher_metrics['accuracy']:.2f}% "
                f"is below the required {args.teacher_min_accuracy:.2f}%"
            )
    else:
        teacher_metrics = None

    # A teacher consumes RNG while constructing its layers. Reset immediately
    # before the student so CE and KD runs start from identical student weights.
    student = build_student_for_run(args, device)
    parent_provenance = None
    if args.init_from:
        parent_provenance = warm_start_semantic_v4(
            student, args.init_from, device
        )
        args.parent_checkpoint_provenance = parent_provenance
    elif args.resume:
        resume_metadata = load_checkpoint(args.resume, torch.device('cpu'))
        saved_args = resume_metadata.get('args', {})
        if saved_args.get('parent_checkpoint_provenance') is not None:
            args.parent_checkpoint_provenance = saved_args[
                'parent_checkpoint_provenance'
            ]
    configure_backbone_for_epoch(student, 0, args, logger)
    args.total_parameters = sum(p.numel() for p in student.parameters())
    args.model_channels = list(student.channels)
    args.model_depths = list(student.depths)
    args.model_expansion_ratio = student.expansion_ratio
    if hasattr(student, 'backbone_parameters'):
        args.backbone_parameters = sum(
            parameter.numel() for parameter in student.backbone_parameters()
        )
        args.head_parameters = args.total_parameters - args.backbone_parameters
    args.expert_mode = getattr(student, 'expert_mode', args.expert_mode)
    args.expert_tau_list = list(getattr(
        student, 'expert_tau_list', args.expert_tau_list
    ))
    args.expert_parameters = sum(
        parameter.numel() for name, parameter in student.named_parameters()
        if name.startswith('classifier.expert_heads.')
    )
    args.hierarchy_mode = getattr(student, 'hierarchy_mode', args.hierarchy_mode)
    args.hierarchy_parameters = sum(
        parameter.numel() for name, parameter in student.named_parameters()
        if name.startswith('hierarchy_')
    )
    if hasattr(student, 'semantic_mask_adapter'):
        args.mask_mode = student.mask_mode
        args.mask_fusion_mode = student.mask_fusion_mode
        args.mask_gate_mode = student.mask_gate_mode
        args.mask_gradient_mode = student.mask_gradient_mode
        args.mask_region_dims = list(student.mask_region_dims)
        args.mask_parameters = (
            sum(
                parameter.numel()
                for parameter in student.semantic_mask_adapter.parameters()
            )
            if student.semantic_mask_adapter is not None else 0
        )
        args.semantic_mask_config = student.semantic_mask_config
        args.mask_v3_mode = getattr(student, 'mask_v3_mode', 'full')
        args.mask_v3_token_dim = getattr(student, 'mask_v3_token_dim', 192)
        args.mask_v3_heads = getattr(student, 'mask_v3_heads', 4)
        args.mask_v3_local_width = getattr(
            student, 'mask_v3_local_width', 176
        )
        args.mask_v3_residual_width = getattr(
            student, 'mask_v3_residual_width', 224
        )
        args.mask_v3_region_dims = list(getattr(
            student, 'mask_v3_region_dims', (96, 128, 192)
        ))
        args.mask_v3_parameters = (
            sum(
                parameter.numel()
                for parameter in student.semantic_mask_adapter.parameters()
            )
            if args.mask_mode == 'semantic_v3' else 0
        )
        args.valence_topk_ratio = getattr(student, 'valence_topk_ratio', 0.25)
        args.valence_gate_mode = getattr(student, 'valence_gate_mode', 'mouth')
        args.valence_parameters = (
            sum(
                parameter.numel()
                for name, parameter in student.semantic_mask_adapter.named_parameters()
                if name.startswith('valence_')
            )
            if args.mask_mode == 'semantic_v4' else 0
        )
    args.teacher_provenance = provenance
    args.teacher_validation = (
        metrics_to_json(teacher_metrics) if teacher_metrics is not None else None
    )
    args.teacher_blend_mode = 'single_teacher'
    args.train_samples = len(train_dataset)
    args.val_samples = len(val_dataset)
    args.train_class_counts = train_dataset.class_counts.tolist()
    if args.tail_kd_gamma > 0:
        # Tail-KD class weights from the training class frequencies. Stored on
        # args (as a plain list, JSON-safe) so the epoch trainer can use them.
        counts = torch.tensor(
            args.train_class_counts, dtype=torch.float32
        ).clamp_min(1.0)
        tail_class_weights = (counts.max() / counts) ** args.tail_kd_gamma
        args.tail_class_weights = tail_class_weights.tolist()
        logger.log(
            f'tail-kd: gamma={args.tail_kd_gamma} class weights='
            + ','.join(f'{w:.2f}' for w in tail_class_weights.tolist())
        )
    else:
        args.tail_class_weights = None
    args.balance_sampler_manifest = getattr(
        train_dataset, 'sampler_manifest', None
    )
    supcon_head = (
        BalancedSupConHead(student.feature_dim, args.supcon_dim).to(device)
        if args.use_balanced_supcon else None
    )
    bcl_head = (
        BalancedBCLHead(
            student.feature_dim,
            projection_dim=args.bcl_projection_dim,
            num_classes=args.num_classes,
        ).to(device)
        if args.bcl_weight > 0.0 else None
    )
    proco_head = (
        ProCoLiteHead(
            student.feature_dim,
            projection_dim=args.proco_projection_dim,
            num_classes=args.num_classes,
        ).to(device)
        if args.proco_weight > 0.0 else None
    )
    args.supcon_parameters = (
        sum(parameter.numel() for parameter in supcon_head.parameters())
        if supcon_head is not None else 0
    )
    args.bcl_parameters = (
        sum(parameter.numel() for parameter in bcl_head.parameters())
        if bcl_head is not None else 0
    )
    args.proco_parameters = (
        sum(parameter.numel() for parameter in proco_head.parameters())
        if proco_head is not None else 0
    )
    with (logger.save_dir / 'run_config.json').open('w', encoding='utf-8') as handle:
        json.dump(vars(args), handle, indent=2)

    if args.classification_loss == 'focal':
        criterion = FocalLoss(
            gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
        )
    elif args.classification_loss in {
            'balanced_softmax', 'logit_adjustment'}:
        criterion = LogitAdjustedCrossEntropy(
            train_dataset.class_counts,
            tau=(
                1.0 if args.classification_loss == 'balanced_softmax'
                else args.logit_adjustment_tau
            ),
            label_smoothing=args.label_smoothing,
        ).to(device)
    elif args.classification_loss == 'ldam':
        criterion = LDAMLoss(
            train_dataset.class_counts,
            max_margin=args.ldam_max_margin,
            scale=args.ldam_scale,
            label_smoothing=args.label_smoothing,
        ).to(device)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(student, args, logger)
    if supcon_head is not None:
        optimizer.add_param_group({
            'params': list(supcon_head.parameters()),
            'lr': args.lr,
            'lr_scale': 1.0,
            'name': 'training_only_supcon',
        })
    if bcl_head is not None:
        optimizer.add_param_group({
            'params': list(bcl_head.parameters()),
            'lr': args.lr,
            'lr_scale': 1.0,
            'name': 'training_only_bcl',
        })
    if proco_head is not None:
        optimizer.add_param_group({
            'params': list(proco_head.parameters()),
            'lr': args.lr,
            'lr_scale': 1.0,
            'name': 'training_only_proco',
        })
    scheduler = build_scheduler(optimizer, train_loader, args)
    scaler = create_grad_scaler(args.use_amp)
    ema = ModelEMA(student, decay=args.ema_decay) if args.use_ema else None

    # Align stochastic training streams across optional student heads. Resume
    # restores the checkpoint RNG state after this reset.
    seed_everything(args.seed, args.deterministic)

    start_epoch = 0
    best_score = -float('inf')
    best_acc = 0.0
    best_mean_acc = 0.0
    patience_counter = 0
    stopped_for_health = False
    swa_model = None
    swa_snapshots = 0
    best_path = logger.save_dir / 'best_model.pth'
    last_path = logger.save_dir / 'last_model.pth'
    objective_paths = {
        'accuracy': logger.save_dir / 'best_accuracy_model.pth',
        'mean_class_acc': logger.save_dir / 'best_mca_model.pth',
        'macro_f1': logger.save_dir / 'best_macro_f1_model.pth',
    }
    objective_best_scores = {
        metric: -float('inf') for metric in objective_paths
    }
    distill_metrics_path = logger.save_dir / 'distillation_metrics.csv'

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device)
        student.load_state_dict(checkpoint.get('raw_model_state_dict', checkpoint_state(checkpoint)))
        if ema is not None and checkpoint.get('ema_state_dict') is not None:
            ema.ema.load_state_dict(checkpoint['ema_state_dict'])
        if supcon_head is not None:
            supcon_state = checkpoint.get('supcon_head_state_dict')
            if supcon_state is None:
                raise RuntimeError(
                    'resume checkpoint has no Balanced SupCon head state'
                )
            supcon_head.load_state_dict(supcon_state, strict=True)
        if bcl_head is not None:
            bcl_state = checkpoint.get('bcl_head_state_dict')
            if bcl_state is None:
                raise RuntimeError('resume checkpoint has no BCL head state')
            bcl_head.load_state_dict(bcl_state, strict=True)
        if proco_head is not None:
            proco_state = checkpoint.get('proco_head_state_dict')
            if proco_state is None:
                raise RuntimeError('resume checkpoint has no ProCo-lite head state')
            proco_head.load_state_dict(proco_state, strict=True)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if scaler is not None and checkpoint.get('scaler_state_dict') is not None:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch = checkpoint.get('epoch', -1) + 1
        best_score = checkpoint.get('best_score', -float('inf'))
        best_acc = checkpoint.get('best_acc', 0.0)
        best_mean_acc = checkpoint.get('best_mean_acc', 0.0)
        saved_objectives = checkpoint.get('objective_best_scores')
        if isinstance(saved_objectives, dict):
            objective_best_scores.update({
                metric: float(saved_objectives.get(metric, score))
                for metric, score in objective_best_scores.items()
            })
        patience_counter = checkpoint.get('patience_counter', 0)
        logger.restore_history(start_epoch, checkpoint.get('training_history'))
        rng = checkpoint.get('rng_state', {})
        if rng.get('python') is not None:
            random.setstate(rng['python'])
        if rng.get('numpy') is not None:
            np.random.set_state(rng['numpy'])
        if rng.get('torch') is not None:
            torch.set_rng_state(rng['torch'].cpu())
        if device.type == 'cuda' and rng.get('cuda') is not None:
            torch.cuda.set_rng_state_all([
                state.cpu() for state in rng['cuda']
            ])
        if rng.get('train_loader_generator') is not None and train_loader.generator is not None:
            train_loader.generator.set_state(
                rng['train_loader_generator'].cpu()
            )
        logger.log(f'resumed distillation from epoch {start_epoch}')

    for epoch in range(start_epoch, args.epochs):
        args.training_epoch_index = epoch
        configure_backbone_for_epoch(student, epoch, args, logger)
        configure_mask_for_training(student, args)
        started = time.time()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        set_warmup_lr(optimizer, epoch, args)
        if (args.swa_start_epoch is not None
                and epoch >= args.swa_start_epoch
                and args.swa_lr is not None):
            # SWA phase: replace the scheduled lr with a small constant.
            for group in optimizer.param_groups:
                group['lr'] = args.swa_lr
        learning_rate = optimizer.param_groups[0]['lr']
        train_metrics = train_distillation_epoch(
            student,
            teacher,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            scaler,
            ema,
            device,
            args,
            supcon_head=supcon_head,
            bcl_head=bcl_head,
            proco_head=proco_head,
        )
        eval_model = ema.ema if ema is not None else student
        configure_mask_for_evaluation(eval_model)
        val_metrics = evaluate(
            eval_model,
            val_loader,
            nn.CrossEntropyLoss(),
            device,
            args.num_classes,
        )
        selection_score = distillation_selection_score(
            val_metrics, args.selection_metric,
            args.selection_accuracy_floor, args.selection_reference,
            args.selection_tail_recall_max_drop,
        )
        retention_details = None
        if args.selection_reference is not None:
            _eligible, retention_details = distillation_retention_eligible(
                val_metrics, args.selection_reference, args.selection_tail_recall_max_drop
            )
            with (logger.save_dir / 'retention_checks.jsonl').open(
                'a', encoding='utf-8'
            ) as handle:
                handle.write(json.dumps({
                    'epoch': epoch + 1, 'eligible': _eligible,
                    'details': retention_details,
                }) + '\n')
        scheduler_metrics = dict(val_metrics)
        scheduler_metrics[args.selection_metric] = selection_score
        step_epoch_scheduler(scheduler, epoch, scheduler_metrics, args)
        logger.update(train_metrics, val_metrics)
        logger.save_history()
        append_distillation_record(
            distill_metrics_path,
            epoch + 1,
            train_metrics,
            val_metrics,
        )

        score = selection_score
        objective_improved = {
            metric: float(val_metrics[metric]) > objective_best_scores[metric]
            for metric in objective_paths
        }
        for metric, improved in objective_improved.items():
            if improved:
                objective_best_scores[metric] = float(val_metrics[metric])
        is_best = score > best_score
        if is_best:
            best_score = score
            best_acc = val_metrics['accuracy']
            best_mean_acc = val_metrics['mean_class_acc']
            patience_counter = 0
        else:
            patience_counter += 1

        memory_stats = {}
        if device.type == 'cuda':
            memory_stats = {
                'peak_mib': torch.cuda.max_memory_allocated(device) / 1024 / 1024,
                'allocated_mib': torch.cuda.memory_allocated(device) / 1024 / 1024,
                'reserved_mib': torch.cuda.memory_reserved(device) / 1024 / 1024,
            }
        health_record = evaluate_training_health(
            student,
            logger,
            epoch + 1,
            args,
            train_metrics,
        )
        logger.save_epoch_record(
            epoch=epoch + 1,
            elapsed_seconds=time.time() - started,
            learning_rate=learning_rate,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            memory_stats=memory_stats,
            best_score=best_score,
            is_best=is_best,
            patience_counter=patience_counter,
            scaler_scale=scaler.get_scale() if scaler is not None else 1.0,
        )
        logger.log(
            f"epoch={epoch + 1}/{args.epochs} "
            f"loss={train_metrics['loss']:.4f} "
            f"hard={train_metrics['hard_loss']:.4f} "
            f"kd={train_metrics['logit_kd_loss']:.4f} "
            f"branch_kd={train_metrics['branch_kd_loss']:.4f} "
            + (
                f"minority_con={train_metrics['minority_contrastive_loss']:.4f} "
                if args.minority_contrastive_weight > 0.0 else ''
            )
            + f"val_acc={val_metrics['accuracy']:.2f} "
            f"val_mca={val_metrics['mean_class_acc']:.2f} "
            f"val_f1={val_metrics['macro_f1']:.2f}"
            + (
                f" mouth_dice={val_metrics['mask_mouth_dice']:.3f} "
                f"upper_dice={val_metrics['mask_upper_face_dice']:.3f} "
                f"mask_area_dev={val_metrics['mask_max_foreground_area_deviation']:.3f}"
                if args.mask_mode in SEMANTIC_MASK_MODES else ''
            )
            + (
                f" valence_acc={val_metrics['valence_accuracy']:.2f} "
                f"valence_area_dev={val_metrics['valence_area_relative_deviation']:.3f}"
                if args.mask_mode == 'semantic_v4' else ''
            )
        )

        selected_model = ema.ema if ema is not None else student
        selection_eligible = (
            val_metrics['accuracy'] >= args.selection_accuracy_floor
            and (retention_details is None or retention_details['eligible'])
        )
        payload = {
            'format_version': 3,
            'epoch': epoch,
            'selection_metric': args.selection_metric,
            'selection_eligible': selection_eligible,
            'retention_check': retention_details,
            'best_score': float(best_score),
            'best_acc': float(best_acc),
            'best_mean_acc': float(best_mean_acc),
            'objective_best_scores': objective_best_scores,
            'patience_counter': patience_counter,
            'model_state_dict': selected_model.state_dict(),
            'raw_model_state_dict': student.state_dict(),
            'ema_state_dict': ema.ema.state_dict() if ema is not None else None,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'args': vars(args),
            'training_history': logger.history,
            'teacher_provenance': provenance,
            'supcon_head_state_dict': (
                supcon_head.state_dict() if supcon_head is not None else None
            ),
            'bcl_head_state_dict': (
                bcl_head.state_dict() if bcl_head is not None else None
            ),
            'proco_head_state_dict': (
                proco_head.state_dict() if proco_head is not None else None
            ),
            'rng_state': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'train_loader_generator': (
                    train_loader.generator.get_state()
                    if train_loader.generator is not None else None
                ),
            },
        }
        if device.type == 'cuda':
            payload['rng_state']['cuda'] = torch.cuda.get_rng_state_all()
        if scaler is not None:
            payload['scaler_state_dict'] = scaler.state_dict()

        if is_best:
            save_checkpoint_atomic(payload, best_path)
            if args.mask_mode in SEMANTIC_MASK_MODES:
                save_semantic_mask_audit(
                    selected_model,
                    val_loader,
                    device,
                    logger.save_dir / 'mask_audit',
                    epoch + 1,
                )
            save_state_dict_only(selected_model, logger.save_dir / 'best_state_dict.pth')
            with (logger.save_dir / 'best_metrics.json').open('w', encoding='utf-8') as handle:
                json.dump({
                    'epoch': epoch + 1,
                    'selection_metric': args.selection_metric,
                    'selection_eligible': selection_eligible,
                    'retention_check': retention_details,
                    'best_score': float(best_score),
                    'validation': metrics_to_json(val_metrics),
                    'teacher_validation': (
                        metrics_to_json(teacher_metrics)
                        if teacher_metrics is not None else None
                    ),
                    'distillation': {
                        'temperature': args.temperature,
                        'hard_label_weight': args.hard_label_weight,
                        'logit_kd_weight': args.logit_kd_weight,
                        'branch_kd_weight': args.branch_kd_weight,
                    },
                    'args': vars(args),
                }, handle, indent=2)
        for metric, improved in objective_improved.items():
            if improved:
                objective_payload = dict(payload)
                objective_payload.update({
                    'selection_metric': metric,
                    'best_score': objective_best_scores[metric],
                })
                save_checkpoint_atomic(
                    objective_payload, objective_paths[metric]
                )
        save_checkpoint_atomic(payload, last_path)
        write_training_status(args, 'running', completed_epochs=epoch + 1,
                              last_checkpoint_sha256=file_sha256(last_path))

        if (args.swa_start_epoch is not None
                and epoch >= args.swa_start_epoch):
            # SWA: average the selection source (EMA weights when enabled)
            # over the late-training trajectory.
            if swa_model is None:
                swa_model = AveragedModel(selected_model)
                logger.log(
                    f'swa: start averaging eval-model weights from '
                    f'epoch {epoch + 1}'
                )
            else:
                swa_model.update_parameters(selected_model)
            swa_snapshots += 1

        if health_record is not None and health_record['action'] == 'stop':
            stopped_for_health = True
            with (logger.save_dir / 'health_stop.json').open('w', encoding='utf-8') as handle:
                json.dump(health_record, handle, indent=2)
            break
        if patience_counter >= args.patience:
            logger.log(f'early stopping after {args.patience} stale epochs')
            break

    if swa_model is not None and swa_snapshots > 0:
        swa_module = swa_model.module
        logger.log(
            f'swa: recomputing batch-norm statistics over the training set '
            f'({swa_snapshots} averaged snapshots)'
        )
        if args.dataset == 'rafdb':
            # Fresh plain-transform loader: the long-lived training loader is
            # not reliably re-iterable at teardown (observed zero-batch pass),
            # and BN statistics should be estimated on clean training images.
            bn_loader, _ = get_balanced_dataloader(
                args.data_dir,
                phase='train',
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                balance_method='none',
                adaptive_augment=False,
                val_ratio=args.val_ratio,
                split_seed=args.split_seed,
                split_manifest=args.split_manifest,
                split_manifest_sha256=args.split_manifest_sha256,
            )
        else:
            bn_loader = train_loader
        update_bn(bn_loader, swa_model, device=device)
        swa_module.eval()
        configure_mask_for_evaluation(swa_module)
        swa_val_metrics = evaluate(
            swa_module, val_loader, nn.CrossEntropyLoss(), device,
            args.num_classes,
        )
        swa_path = logger.save_dir / 'swa_model.pth'
        save_checkpoint_atomic({
            'format_version': 3,
            'epoch': args.epochs - 1,
            'selection_metric': args.selection_metric,
            'model_state_dict': swa_module.state_dict(),
            'raw_model_state_dict': swa_module.state_dict(),
            'args': vars(args),
            'teacher_provenance': provenance,
            'swa': {
                'start_epoch': args.swa_start_epoch,
                'swa_lr': args.swa_lr,
                'snapshots': swa_snapshots,
            },
        }, swa_path)
        save_state_dict_only(
            swa_module, logger.save_dir / 'swa_state_dict.pth'
        )
        with (logger.save_dir / 'swa_metrics.json').open('w', encoding='utf-8') as handle:
            json.dump({
                'snapshots': swa_snapshots,
                'validation': metrics_to_json(swa_val_metrics),
            }, handle, indent=2)
        logger.log(
            f"swa: internal-val acc={swa_val_metrics['accuracy']:.2f} "
            f"mca={swa_val_metrics['mean_class_acc']:.2f}; "
            'the official test set stays untouched (final one-time '
            'evaluation only)'
        )

    label = 'health-stopped' if stopped_for_health else 'complete'
    completed_epochs = len(logger.history['val_acc'])
    status = ('health_stopped' if stopped_for_health else
              'early_stopped' if patience_counter >= args.patience and completed_epochs < args.epochs
              else 'completed')
    write_training_status(args, status, completed_epochs=completed_epochs,
                          best_checkpoint=str(best_path),
                          best_checkpoint_sha256=(file_sha256(best_path) if best_path.is_file() else None))
    if stopped_for_health:
        raise RuntimeError('training stopped by health checks; inspect health_stop.json')
    logger.log(
        f'distillation {label}: best_acc={best_acc:.2f} '
        f'best_mca={best_mean_acc:.2f}; official test disabled'
    )


def main():
    run_with_training_status(parse_args(), _run_training)


if __name__ == '__main__':
    main()
