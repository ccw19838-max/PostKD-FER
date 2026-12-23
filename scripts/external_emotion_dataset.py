#!/usr/bin/env python3
"""AffectNet/FERPlus manifest and dataset utilities for transfer evaluation."""

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


PROJECT_CLASSES = {
    'Surprise': 0, 'Fear': 1, 'Disgust': 2, 'Happiness': 3,
    'Sadness': 4, 'Anger': 5, 'Neutral': 6,
}
PROJECT_CLASSES_8 = dict(PROJECT_CLASSES, Contempt=7)
AFFECTNET_TO_PROJECT = {
    0: 6, 1: 3, 2: 4, 3: 0, 4: 1, 5: 2, 6: 5,
}
# 8-class variant keeps native label 7 (Contempt) as project class 7.
AFFECTNET8_TO_PROJECT = {**AFFECTNET_TO_PROJECT, 7: 7}
INVALID_AFFECTNET_LABELS = {7, 8, 9, 10}
INVALID_AFFECTNET_LABELS_8 = {8, 9, 10}
FERPLUS_COLUMNS = (
    'neutral', 'happiness', 'surprise', 'sadness', 'anger',
    'disgust', 'fear', 'contempt', 'unknown', 'NF',
)
FERPLUS_TO_PROJECT = {
    'neutral': 6, 'happiness': 3, 'surprise': 0, 'sadness': 4,
    'anger': 5, 'disgust': 2, 'fear': 1,
}


def read_affectnet_csv(csv_path, image_root, split, allowed_labels=None,
                       num_classes=7):
    """Read an AffectNet CSV without touching image bytes.

    num_classes=8 keeps the Contempt class (native label 7) and maps it to
    project class 7; num_classes=7 reproduces the original protocol.
    """
    csv_path = Path(csv_path).resolve()
    image_root = Path(image_root).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if num_classes == 8:
        label_map = AFFECTNET8_TO_PROJECT
        invalid_labels = INVALID_AFFECTNET_LABELS_8
    elif num_classes == 7:
        label_map = AFFECTNET_TO_PROJECT
        invalid_labels = INVALID_AFFECTNET_LABELS
    else:
        raise ValueError('num_classes must be 7 or 8')
    records = []
    with csv_path.open('r', encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {
            'subDirectory_filePath', 'face_x', 'face_y',
            'face_width', 'face_height', 'expression',
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f'AffectNet CSV missing columns: {sorted(missing)}')
        for row in reader:
            raw_label = int(row['expression'])
            if raw_label in invalid_labels:
                continue
            if raw_label not in label_map:
                raise RuntimeError(f'unsupported AffectNet expression: {raw_label}')
            label = label_map[raw_label]
            if allowed_labels is not None and label not in allowed_labels:
                continue
            relative = Path(row['subDirectory_filePath'])
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError(f'invalid AffectNet path: {relative}')
            image_path = (image_root / relative).resolve()
            try:
                image_path.relative_to(image_root)
            except ValueError as exc:
                raise RuntimeError(f'AffectNet path escapes root: {relative}') from exc
            try:
                bbox = [
                    float(row['face_x']), float(row['face_y']),
                    float(row['face_width']), float(row['face_height']),
                ]
            except (TypeError, ValueError):
                continue
            if (
                not all(math.isfinite(value) for value in bbox)
                or bbox[2] <= 0 or bbox[3] <= 0
            ):
                continue
            if not image_path.is_file():
                continue
            records.append({
                'id': relative.as_posix(),
                'path': str(image_path),
                'relative_path': relative.as_posix(),
                'label': label,
                'source_label': raw_label,
                'bbox': bbox,
                'split': split,
            })
    return records


def stratified_records(records, validation_ratio=0.1, seed=42, num_classes=7):
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError('validation_ratio must be in (0, 1)')
    rng = random.Random(seed)
    train, validation = [], []
    for label in range(num_classes):
        group = [record for record in records if record['label'] == label]
        rng.shuffle(group)
        count = max(1, int(round(len(group) * validation_ratio)))
        validation.extend(group[:count])
        train.extend(group[count:])
    return train, validation


def read_ferplus_majority(csv_path, image_root):
    """Read official FERPlus votes and keep unique seven-class majorities."""
    csv_path = Path(csv_path).resolve()
    image_root = Path(image_root).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    records = []
    with csv_path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        normalized = {name.strip(): name for name in reader.fieldnames or []}
        missing = set(FERPLUS_COLUMNS).difference(normalized)
        if missing:
            raise RuntimeError(f'FERPlus CSV missing columns: {sorted(missing)}')
        image_column = next((
            normalized.get(candidate) for candidate in
            ('Image name', 'image_name', 'filename')
            if normalized.get(candidate)
        ), None)
        usage_column = next((
            normalized.get(candidate) for candidate in
            ('Usage', 'usage', 'split')
            if normalized.get(candidate)
        ), None)
        if image_column is None or usage_column is None:
            raise RuntimeError('FERPlus CSV requires image name and Usage columns')
        split_mapping = {
            'training': 'train', 'publictest': 'val',
            'privatetest': 'test', 'train': 'train',
            'val': 'val', 'test': 'test',
        }
        for row in reader:
            votes = [int(row[normalized[name]]) for name in FERPLUS_COLUMNS]
            maximum = max(votes)
            winners = [index for index, value in enumerate(votes) if value == maximum]
            if maximum <= 0 or len(winners) != 1:
                continue
            winner = FERPLUS_COLUMNS[winners[0]]
            if winner not in FERPLUS_TO_PROJECT:
                continue
            usage = row[usage_column].strip().lower()
            if usage not in split_mapping:
                raise RuntimeError(f'unsupported FERPlus Usage value: {usage}')
            relative = Path(row[image_column].strip())
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError(f'invalid FERPlus image path: {relative}')
            image_path = (image_root / relative).resolve()
            if not image_path.is_file():
                continue
            records.append({
                'id': relative.as_posix(), 'path': str(image_path),
                'relative_path': relative.as_posix(),
                'label': FERPLUS_TO_PROJECT[winner],
                'source_label': winner, 'bbox': None,
                'split': split_mapping[usage], 'votes': votes,
            })
    return records


def write_external_manifest(records, path, metadata=None):
    path = Path(path).resolve()
    payload = {
        'schema': 'saber-fer.external-manifest.v1',
        'records': records,
        'class_counts': dict(Counter(record['label'] for record in records)),
        'metadata': metadata or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2) + '\n').encode('utf-8')
    path.write_bytes(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    path.with_suffix(path.suffix + '.sha256').write_text(
        f'{digest}  {path.name}\n', encoding='ascii'
    )


class ExternalEmotionDataset(Dataset):
    def __init__(self, manifest, transform=None, expected_sha256=None):
        manifest = Path(manifest)
        encoded = manifest.read_bytes()
        digest = hashlib.sha256(encoded).hexdigest()
        if expected_sha256 and digest.lower() != str(expected_sha256).lower():
            raise RuntimeError(
                f'external manifest SHA-256 mismatch: expected='
                f'{expected_sha256}, actual={digest}'
            )
        payload = json.loads(encoded.decode('utf-8'))
        if payload.get('schema') != 'saber-fer.external-manifest.v1':
            raise RuntimeError(f'unsupported external manifest: {manifest}')
        self.records = payload['records']
        self.manifest_sha256 = digest
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = Image.open(record['path']).convert('RGB')
        if record.get('bbox') is not None:
            left, top, width, height = record['bbox']
            left = max(0.0, min(float(image.width - 1), left))
            top = max(0.0, min(float(image.height - 1), top))
            right = max(left + 1.0, min(float(image.width), left + width))
            bottom = max(top + 1.0, min(float(image.height), top + height))
            image = image.crop((left, top, right, bottom))
        return self.transform(image), int(record['label']), record['id']


def affectnet_preflight(root):
    root = Path(root).resolve()
    lists = root / 'Manually_Annotated_file_lists.zip'
    archives = root / 'Manually_Annotated'
    extracted_candidates = (
        root / 'extracted' / 'Manually_Annotated_Images',
        root / 'Manually_Annotated_Images',
    )
    extracted_root = next(
        (path for path in extracted_candidates if path.is_dir()), None
    )
    return {
        'root': str(root),
        'label_archive': str(lists),
        'label_archive_exists': lists.is_file(),
        'manual_archive_parts': sorted(
            str(path) for path in archives.glob('Manually_Annotated.part*.rar')
        ),
        'images_extracted': extracted_root is not None,
        'image_root': str(extracted_root) if extracted_root else None,
        'training_csv': str(root / 'labels' / 'training.csv'),
        'validation_csv': str(root / 'labels' / 'validation.csv'),
        'required_commands': [
            '7z x Manually_Annotated_file_lists.zip -o<label_dir>',
            '7z x Manually_Annotated/Manually_Annotated.part01.rar -o<image_root>',
        ],
        'mapping': AFFECTNET_TO_PROJECT,
        'invalid_labels_dropped': sorted(INVALID_AFFECTNET_LABELS),
    }


def ferplus_preflight(root):
    root = Path(root).resolve()
    csv_candidates = tuple(root.rglob('fer2013new.csv')) if root.exists() else ()
    return {
        'root': str(root),
        'exists': root.exists(),
        'vote_csv_candidates': [str(path) for path in csv_candidates],
        'status': 'ready' if csv_candidates else 'missing_official_files',
        'protocol': (
            'unique majority vote; drop contempt/unknown/NF and vote ties; '
            'map seven classes to SABER order'
        ),
    }
