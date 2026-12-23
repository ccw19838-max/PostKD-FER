"""Reconstructed, evaluation-only FERPlus entry point. No per-image outputs."""
import argparse
import csv
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.verify_results import CLASSES, FER_SUPPORT, NAMES, SEEDS, scores

VOTES = ('neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust',
         'fear', 'contempt', 'unknown', 'nf')
INDEX = {name.lower(): i for i, name in enumerate(CLASSES)}
TOTAL = {'Training': 28709, 'PublicTest': 3589, 'PrivateTest': 3589}


def majority(row):
    """Drop one-vote labels, then require a strict majority across all ten labels."""
    counts = [int(row[name]) for name in VOTES]
    if min(counts) < 0:
        raise ValueError('Negative vote count')
    cleaned = [v if v > 1 else 0 for v in counts]
    best = max(cleaned)
    if 2 * best <= sum(cleaned):
        return None
    return INDEX.get(VOTES[cleaned.index(best)])


def read_split(directory):
    # The two files must be the original CSVs in the same row order.
    with (directory / 'fer2013.csv').open(encoding='utf-8-sig', newline='') as f, \
         (directory / 'fer2013new.csv').open(encoding='utf-8-sig', newline='') as g:
        images, votes = csv.DictReader(f), csv.DictReader(g)
        for reader in (images, votes):
            reader.fieldnames = [v.strip().lower() for v in reader.fieldnames]
        groups, support, samples = Counter(), Counter(), []
        for n, (image, row) in enumerate(zip_longest(images, votes), 1):
            if image is None or row is None or image['usage'].strip() != row['usage'].strip():
                raise ValueError(f'CSV alignment failed at data row {n}')
            group = image['usage'].strip()
            groups[group] += 1
            if group != 'PrivateTest':
                continue
            label = majority(row)
            if label is None:
                continue
            pixels = bytes(map(int, image['pixels'].split()))
            if len(pixels) != 48 * 48:
                raise ValueError(f'Unexpected pixel count at data row {n}')
            support[label] += 1
            samples.append((pixels, label))
    if groups != TOTAL or tuple(support[i] for i in range(7)) != FER_SUPPORT:
        raise ValueError(f'Check dataset versions. Found {groups} and class counts {support}')
    return samples


def image_array(pixels):
    import numpy as np
    from PIL import Image
    rgb = Image.frombytes('L', (48, 48), pixels).convert('RGB')
    rgb = rgb.resize((224, 224), resample=Image.Resampling.BILINEAR)
    a = np.asarray(rgb, dtype=np.float32) / np.float32(255)
    a -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    a /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return a.transpose(2, 0, 1).copy()


def teacher_model():
    import torch
    from scripts.training.train_mfer_distillation import build_poster_teacher
    p = ROOT / 'third_party' / 'POSTER_V2'
    args = SimpleNamespace(
        poster_root=str(p), num_classes=7,
        teacher_checkpoint=str(p / 'checkpoint/raf-db-model_best.pth'),
        poster_ir_weight=str(p / 'models/ir50.pth'),
        poster_landmark_weight=str(p / 'models/pretrain/mobilefacenet_model_best.pth.tar'))
    teacher, _, _ = build_poster_teacher(args, torch.device('cpu'))
    return teacher


def evaluate(model, samples, teacher=False):
    import torch
    batch = 16 if teacher else 32
    cm = [[0] * 7 for _ in range(7)]
    model.eval()
    start = 0
    with torch.inference_mode():
        while start < len(samples):
            size = 4 if teacher and start == 0 else batch
            subset = samples[start:start + size]
            x = torch.stack([torch.from_numpy(image_array(p)) for p, _ in subset])
            y = model(x)
            if isinstance(y, dict):
                y = y['logits']
            if isinstance(y, (tuple, list)):
                y = y[0]
            if y.shape != (len(subset), 7) or y.dtype != torch.float32 or not torch.isfinite(y).all():
                raise ValueError('Expected seven finite float32 logits per example')
            for (_, target), prediction in zip(subset, y.argmax(1).tolist()):
                cm[target][prediction] += 1
            start += len(subset)
    return {**scores(cm), 'confusion_matrix': cm}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/FERPlus')
    parser.add_argument('--experiment-root', type=Path, default=ROOT / 'experiments/rafdb_paper')
    parser.add_argument('--mode', choices=('check', 'students', 'teacher', 'all'), default='check')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/ferplus')
    args = parser.parse_args()
    samples = read_split(args.data_dir)
    print(f'Validated {len(samples)} retained PrivateTest rows. Class counts: {FER_SUPPORT}')
    if args.mode == 'check':
        return
    import torch
    tasks = []
    if args.mode in ('teacher', 'all'):
        tasks.append(('teacher', None))
    if args.mode in ('students', 'all'):
        for v in NAMES:
            for s in SEEDS:
                rid = f'{v}_seed{s}'
                path = args.experiment_root / rid / 'export/student.ts'
                if not path.is_file():
                    raise FileNotFoundError(path)
                tasks.append((rid, path))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for rid, path in tasks:
        torch.set_num_threads(6 if path is None else 4)
        model = teacher_model() if path is None else torch.jit.load(str(path), map_location='cpu')
        summary = evaluate(model, samples, teacher=path is None)
        output = args.output_dir / (rid + '.json')
        output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(rid, 'accuracy (%)', round(summary['accuracy'], 4))
        del model


if __name__ == '__main__':
    main()
