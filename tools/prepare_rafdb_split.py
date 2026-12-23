#!/usr/bin/env python3
"""Prepare a fixed RAF-DB train/validation split locally, without torch or GPU.

Uses the existing reader's NumPy seed-42 class-stratified split, then groups any
byte-identical training images onto one side. Any needed swap uses a same-class
singleton and preserves the exact class counts. Official test is unchanged.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_split(root=ROOT):
    import numpy as np
    root = Path(root).resolve()
    data = root / 'data/RAF-DB'
    label_path = data / 'EmoLabel/list_patition_label.txt'
    records = []
    hashes = defaultdict(list)
    seen = set()
    for line_number, line in enumerate(label_path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or not re.fullmatch(r'(train|test)_\d+\.jpg', fields[0]) or fields[0] in seen:
            raise ValueError(f'invalid or duplicate official label row {line_number}')
        name, label = fields[0], int(fields[1]) - 1
        if label not in range(7):
            raise ValueError(f'invalid official label at row {line_number}')
        seen.add(name)
        relative = 'Image/aligned/' + name.replace('.jpg', '_aligned.jpg')
        digest = file_sha(data / relative)
        record = {'path': relative, 'label': label}
        hashes[digest].append(record)
        if name.startswith('train_'):
            records.append(record)
    counts = Counter('train' if name.startswith('train_') else 'test' for name in seen)
    if counts != {'train': 12271, 'test': 3068}:
        raise ValueError(f'expected the complete official Basic split, observed {counts}')
    duplicate_groups = [group for group in hashes.values() if len(group) > 1]
    for group in duplicate_groups:
        if len({Path(item['path']).name.split('_')[0] for item in group}) > 1:
            raise ValueError('byte-identical images cross official train/test; inspect provenance before generating this split')
    rng = np.random.default_rng(42)
    membership = {}
    targets = {}
    for label in range(7):
        group = [item for item in records if item['label'] == label]
        order = rng.permutation(len(group))
        count = max(1, int(round(len(group) * 0.15)))
        selected = set(order[:count].tolist())
        targets[str(label)] = count
        for index, item in enumerate(group):
            membership[item['path']] = 'val' if index in selected else 'train'
    duplicated = {item['path'] for group in duplicate_groups for item in group}
    adjustments = []
    for group in duplicate_groups:
        if Path(group[0]['path']).name.startswith('test_'):
            continue
        if len({membership[item['path']] for item in group}) < 2:
            continue
        for item in group:
            if membership[item['path']] == 'val':
                replacement = next((candidate for candidate in records
                                    if candidate['label'] == item['label']
                                    and candidate['path'] not in duplicated
                                    and membership[candidate['path']] == 'train'), None)
                if replacement is None:
                    raise ValueError('cannot group byte duplicates without changing per-class counts')
                membership[item['path']] = 'train'
                membership[replacement['path']] = 'val'
                adjustments.append({'moved_to_train': item['path'], 'moved_to_val': replacement['path'],
                                    'class': item['label'], 'reason': 'keep byte-identical group together'})
    # Preserve the exact per-class ordering used by the existing dataset reader.
    ordered = [item for label in range(7) for item in records if item['label'] == label]
    splits = {name: [item for item in ordered if membership[item['path']] == name] for name in ('train', 'val')}
    for group in duplicate_groups:
        training_group = [item for item in group if item['path'] in membership]
        if len({membership[item['path']] for item in training_group}) > 1:
            raise RuntimeError('byte duplicate grouping failed')
    return {'schema': 'saber-fer.raf-split.v1', 'purpose': 'fixed_postkd_rafdb_internal_validation',
            'split_seed': 42, 'val_ratio': 0.15, 'label_sha256': file_sha(label_path),
            'counts': {name: len(items) for name, items in splits.items()},
            'class_counts': {name: {str(label): sum(item['label'] == label for item in items) for label in range(7)}
                             for name, items in splits.items()},
            'official_test_included': False, 'official_test_modified': False,
            'byte_duplicate_audit': {'training_groups': [group for group in duplicate_groups if Path(group[0]['path']).name.startswith('train_')],
                                     'official_test_group_count': sum(Path(group[0]['path']).name.startswith('test_') for group in duplicate_groups),
                                     'official_train_test_overlap_groups': 0,
                                     'internal_train_val_overlap_groups_after_grouping': 0,
                                     'scope': 'SHA-256 byte identity only; not an identity-level or perceptual near-duplicate audit',
                                     'adjustments': adjustments},
            'splits': splits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    payload = create_split(root)
    output = root / 'reports/rafdb_split_manifest.json'
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if output.exists() and output.read_text(encoding='utf-8') != serialized:
        raise FileExistsError('existing split manifest differs; preserve it and audit the inputs before replacing it')
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        output.write_text(serialized, encoding='utf-8')
    print(json.dumps({'path': str(output), 'sha256': file_sha(output), 'counts': payload['counts'],
                      'byte_duplicate_adjustments': payload['byte_duplicate_audit']['adjustments']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
