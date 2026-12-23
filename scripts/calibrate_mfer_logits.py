#!/usr/bin/env python3
"""Fit a small, validation-only logit calibrator for RAF-DB MFER models.

The script never constructs an official test loader.  It writes a calibration
file containing the checkpoint digest, class priors, cross-fit metrics and the
single scalar bias that inference should apply to seven-class logits.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.dataset_rafdb_balanced import get_balanced_dataloader
from scripts.training.train_mfer_optimized import (
    configure_cuda_memory_limit,
    create_model_from_config,
    load_checkpoint,
)
from scripts.training.semantic_mask_utils import unpack_batch


EMOTION_NAMES = [
    'Surprise', 'Fear', 'Disgust', 'Happiness',
    'Sadness', 'Anger', 'Neutral',
]
MINORITY_CLASSES = (1, 2)


def calibration_bias(payload, dtype=torch.float32, device=None):
    """Convert a calibration JSON payload to an additive logit bias."""
    method = payload.get('selected_method', 'none')
    raw_value = payload.get('selected_value', 0.0)
    value = (
        raw_value if isinstance(raw_value, (dict, list, tuple))
        else float(raw_value)
    )
    if method == 'prior':
        priors = np.asarray(payload['training_class_priors'], dtype=np.float64)
        bias = -value * np.log(np.clip(priors, 1e-8, None))
    elif method == 'minority_bias':
        bias = np.zeros(7, dtype=np.float64)
        bias[list(MINORITY_CLASSES)] = value
    elif method == 'minority_independent_bias':
        bias = np.zeros(7, dtype=np.float64)
        values = payload.get('selected_values', value)
        if isinstance(values, dict):
            bias[1] = float(values.get('fear', 0.0))
            bias[2] = float(values.get('disgust', 0.0))
        else:
            values = list(values)
            if len(values) != 2:
                raise ValueError('independent minority calibration needs two values')
            bias[1], bias[2] = map(float, values)
    elif method == 'none':
        bias = np.zeros(7, dtype=np.float64)
    else:
        raise ValueError(f'unsupported calibration method: {method}')
    return torch.as_tensor(bias, dtype=dtype, device=device)


def load_calibration(path, checkpoint_path):
    """Load calibration and reject a checkpoint/calibration mismatch."""
    calibration_path = Path(path)
    payload = json.loads(calibration_path.read_text(encoding='utf-8'))
    expected = payload.get('checkpoint_sha256')
    actual = sha256(checkpoint_path)
    if expected != actual:
        raise RuntimeError(
            'calibration checkpoint SHA-256 mismatch: '
            f'expected={expected}, actual={actual}'
        )
    return payload


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(logits, labels):
    predictions = logits.argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, labels=np.arange(7))
    totals = matrix.sum(axis=1)
    class_acc = np.divide(
        matrix.diagonal(), totals, out=np.zeros(7, dtype=np.float64),
        where=totals > 0,
    ) * 100.0
    return {
        'accuracy': float(np.mean(predictions == labels) * 100.0),
        'mean_class_acc': float(class_acc.mean()),
        'macro_f1': float(
            f1_score(labels, predictions, labels=np.arange(7),
                     average='macro', zero_division=0) * 100.0
        ),
        'class_acc': class_acc.tolist(),
        'minority_mean_acc': float(class_acc[list(MINORITY_CLASSES)].mean()),
        'confusion_matrix': matrix.tolist(),
    }


def logit_margin_diagnostics(logits, labels):
    """Summarize the known Fear/Disgust decision-boundary margins."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    definitions = {
        'fear': (1, {'surprise': 0, 'sadness': 4}),
        'disgust': (2, {'neutral': 6, 'sadness': 4, 'anger': 5}),
    }
    result = {}
    for name, (target, rivals) in definitions.items():
        selected = logits[labels == target]
        if not len(selected):
            result[name] = {'samples': 0, 'rivals': {}}
            continue
        rival_indices = list(rivals.values())
        hardest = selected[:, target] - selected[:, rival_indices].max(axis=1)
        record = {
            'samples': int(len(selected)),
            'hardest_margin_mean': float(hardest.mean()),
            'hardest_margin_std': float(hardest.std()),
            'hardest_margin_median': float(np.median(hardest)),
            'hardest_margin_positive_rate': float(np.mean(hardest > 0)),
            'rivals': {},
        }
        for rival_name, rival_index in rivals.items():
            values = selected[:, target] - selected[:, rival_index]
            record['rivals'][rival_name] = {
                'mean': float(values.mean()),
                'std': float(values.std()),
                'median': float(np.median(values)),
                'positive_rate': float(np.mean(values > 0)),
            }
        result[name] = record
    return result


def apply_calibration(logits, method, value, priors):
    adjusted = np.asarray(logits, dtype=np.float64).copy()
    if method == 'prior':
        adjusted -= float(value) * np.log(priors)[None, :]
    elif method == 'minority_bias':
        adjusted[:, list(MINORITY_CLASSES)] += float(value)
    elif method == 'minority_independent_bias':
        if isinstance(value, dict):
            adjusted[:, 1] += float(value.get('fear', 0.0))
            adjusted[:, 2] += float(value.get('disgust', 0.0))
        else:
            values = list(value)
            if len(values) != 2:
                raise ValueError('independent minority calibration needs two values')
            adjusted[:, 1] += float(values[0])
            adjusted[:, 2] += float(values[1])
    elif method != 'none':
        raise ValueError(f'unsupported calibration method: {method}')
    return adjusted


def calibration_selection_key(candidate, value=0.0, regularizer=0.0):
    """Rank feasible calibration candidates by MCA, then Macro-F1."""
    if isinstance(value, dict):
        magnitude = sum(float(item) ** 2 for item in value.values())
    elif isinstance(value, (list, tuple, np.ndarray)):
        magnitude = sum(float(item) ** 2 for item in value)
    else:
        magnitude = float(value) ** 2
    return (
        float(candidate['mean_class_acc'])
        - float(regularizer) * magnitude,
        float(candidate['macro_f1']),
        -magnitude,
    )


def fit_scalar(logits, labels, method, priors, accuracy_floor):
    baseline = metrics(logits, labels)
    if method == 'prior':
        grid = np.linspace(0.0, 1.2, 61)
        regularizer = 0.0
    elif method == 'minority_bias':
        grid = np.linspace(0.0, 2.0, 81)
        regularizer = 0.01
    else:
        grid = np.asarray([0.0])
        regularizer = 0.0

    candidates = []
    for value in grid:
        candidate = metrics(
            apply_calibration(logits, method, value, priors), labels
        )
        if (
            candidate['accuracy'] + 1e-9 >= accuracy_floor
            and candidate['minority_mean_acc'] + 1e-9
            >= baseline['minority_mean_acc']
        ):
            selection_key = calibration_selection_key(
                candidate, value=value, regularizer=regularizer
            )
            candidates.append((selection_key, float(value), candidate))
    if not candidates:
        return 0.0, baseline
    _selection_key, value, candidate = max(
        candidates, key=lambda item: item[0]
    )
    return value, candidate


def fit_independent_bias(logits, labels, accuracy_floor, regularizer=0.01):
    """Fit separate non-negative Fear and Disgust biases on a fold."""
    baseline = metrics(logits, labels)
    grid = np.linspace(0.0, 2.0, 21)
    candidates = []
    for fear_bias in grid:
        for disgust_bias in grid:
            value = {'fear': float(fear_bias), 'disgust': float(disgust_bias)}
            candidate = metrics(
                apply_calibration(
                    logits, 'minority_independent_bias', value, None
                ), labels
            )
            if (
                candidate['accuracy'] + 1e-9 >= accuracy_floor
                and candidate['class_acc'][1] + 1e-9 >= baseline['class_acc'][1]
                and candidate['class_acc'][2] + 1e-9 >= baseline['class_acc'][2]
            ):
                candidates.append((
                    calibration_selection_key(
                        candidate, value=value, regularizer=regularizer
                    ), value, candidate,
                ))
    if not candidates:
        return {'fear': 0.0, 'disgust': 0.0}, baseline
    _key, value, candidate = max(candidates, key=lambda item: item[0])
    return value, candidate


def collect_logits(model, loader, device):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            images, labels, _ = unpack_batch(batch)
            output = model(images.to(device, non_blocking=True), return_dict=True)
            all_logits.append(output['logits'].float().cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_logits).numpy(), torch.cat(all_labels).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('RAF-DB'))
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--accuracy-floor', type=float, default=85.7)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.50)
    args = parser.parse_args()

    if args.folds < 2:
        raise ValueError('--folds must be at least two')
    run_dir = args.run_dir.resolve()
    config_path = run_dir / 'run_config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'run_config.json not found: {config_path}')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    checkpoint = (
        args.checkpoint.resolve() if args.checkpoint else run_dir / 'best_model.pth'
    )
    if not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')

    # Calibration is intentionally validation-only.  Keep this guard close to
    # loader construction so adding a CLI phase later cannot touch test data.
    phase = 'val'
    if phase == 'test':
        raise RuntimeError('calibration must never access the official test set')

    memory_args = SimpleNamespace(
        cuda_memory_fraction=args.cuda_memory_fraction,
        effective_cuda_memory_fraction=0.0,
        cuda_total_mib=0.0,
        cuda_preexisting_used_mib=0.0,
    )
    configure_cuda_memory_limit(memory_args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reconstruction_config = dict(config)
    if str(reconstruction_config.get('model_size', '')).startswith('timm_'):
        reconstruction_config['pretrained_backbone'] = 'none'
    model = create_model_from_config(reconstruction_config).to(device)
    payload = load_checkpoint(checkpoint, device)
    state = payload.get(
        'model_state_dict', payload.get('ema_state_dict', payload)
    )
    model.load_state_dict(state, strict=True)
    loader, _dataset = get_balanced_dataloader(
        str(args.data_dir.resolve()),
        phase=phase,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        balance_method='none',
        adaptive_augment=False,
        val_ratio=float(config.get('val_ratio', 0.15)),
        split_seed=int(config.get('split_seed', 42)),
        mask_cache_dir=config.get('mask_cache_dir')
        if config.get('mask_mode') in {'semantic', 'semantic_v3', 'semantic_v4'} else None,
    )
    logits, labels = collect_logits(model, loader, device)

    validation_counts = np.bincount(labels, minlength=7).astype(np.float64)
    training_counts = config.get('train_class_counts')
    if training_counts is None:
        _train_loader, train_dataset = get_balanced_dataloader(
            str(args.data_dir.resolve()),
            phase='train',
            batch_size=1,
            num_workers=0,
            balance_method='none',
            adaptive_augment=False,
            val_ratio=float(config.get('val_ratio', 0.15)),
            split_seed=int(config.get('split_seed', 42)),
            mask_cache_dir=config.get('mask_cache_dir')
            if config.get('mask_mode') in {'semantic', 'semantic_v3', 'semantic_v4'} else None,
        )
        training_counts = train_dataset.class_counts.tolist()
    counts = np.asarray(training_counts, dtype=np.float64)
    if counts.shape != (7,) or np.any(counts <= 0):
        raise ValueError('run config has invalid training class counts')
    priors = counts / counts.sum()
    splitter = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    cross_fit = {}
    methods = ('prior', 'minority_bias', 'minority_independent_bias')
    for method in methods:
        fold_records = []
        for calibration_indices, eval_indices in splitter.split(logits, labels):
            if method == 'minority_independent_bias':
                value, fit_metrics = fit_independent_bias(
                    logits[calibration_indices], labels[calibration_indices],
                    args.accuracy_floor,
                )
            else:
                value, fit_metrics = fit_scalar(
                    logits[calibration_indices], labels[calibration_indices],
                    method, priors, args.accuracy_floor,
                )
            eval_metrics = metrics(
                apply_calibration(
                    logits[eval_indices], method, value, priors
                ),
                labels[eval_indices],
            )
            baseline_eval = metrics(logits[eval_indices], labels[eval_indices])
            fold_eligible = bool(
                eval_metrics['accuracy'] >= args.accuracy_floor
                and eval_metrics['class_acc'][1] + 1e-9
                >= baseline_eval['class_acc'][1]
                and eval_metrics['class_acc'][2] + 1e-9
                >= baseline_eval['class_acc'][2]
            )
            fold_records.append({
                'value': value,
                'fit_metrics': fit_metrics,
                'baseline_eval_metrics': baseline_eval,
                'eval_metrics': eval_metrics,
                'eligible': fold_eligible,
            })
        cross_fit[method] = fold_records

    def cross_fit_summary(method):
        records = cross_fit[method]
        summary = {}
        for metric_name in (
                'accuracy', 'mean_class_acc', 'macro_f1',
                'minority_mean_acc'):
            values = [
                record['eval_metrics'][metric_name] for record in records
            ]
            summary[metric_name] = float(np.mean(values))
            summary[f'{metric_name}_std'] = float(np.std(values))
        summary['baseline_minority_mean_acc'] = float(np.mean([
            record['baseline_eval_metrics']['minority_mean_acc']
            for record in records
        ]))
        summary['class_acc'] = np.mean([
            record['eval_metrics']['class_acc'] for record in records
        ], axis=0).tolist()
        summary['class_acc_std'] = np.std([
            record['eval_metrics']['class_acc'] for record in records
        ], axis=0).tolist()
        summary['baseline_class_acc'] = np.mean([
            record['baseline_eval_metrics']['class_acc'] for record in records
        ], axis=0).tolist()
        summary['eligible_folds'] = int(sum(
            record['eligible'] for record in records
        ))
        summary['eligible'] = bool(
            summary['accuracy'] >= args.accuracy_floor
            and summary['class_acc'][1] + 1e-9
            >= summary['baseline_class_acc'][1]
            and summary['class_acc'][2] + 1e-9
            >= summary['baseline_class_acc'][2]
            and summary['eligible_folds'] == len(records)
        )
        summary['selection_key'] = (
            [summary['mean_class_acc'], summary['macro_f1']]
            if summary['eligible'] else [-float('inf'), -float('inf')]
        )
        return summary

    cross_fit_summaries = {
        method: cross_fit_summary(method)
        for method in methods
    }

    selected_method = max(
        methods,
        key=lambda method: tuple(
            cross_fit_summaries[method]['selection_key']
        ),
    )
    if not np.isfinite(
        cross_fit_summaries[selected_method]['selection_key'][0]
    ):
        selected_method = 'none'
    if selected_method == 'minority_independent_bias':
        selected_value, selected_metrics = fit_independent_bias(
            logits, labels, args.accuracy_floor
        )
    else:
        selected_value, selected_metrics = fit_scalar(
            logits, labels, selected_method, priors, args.accuracy_floor
        )
    baseline_metrics = metrics(logits, labels)
    result = {
        'format_version': 2,
        'protocol': 'validation_only_three_fold_logit_calibration',
        'run_dir': str(run_dir),
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint),
        'phase_accessed': phase,
        'samples': int(labels.size),
        'emotion_names': EMOTION_NAMES,
        'training_class_counts': counts.tolist(),
        'training_class_priors': priors.tolist(),
        'accuracy_floor': args.accuracy_floor,
        'baseline_validation': baseline_metrics,
        'baseline_logit_margin_diagnostics': logit_margin_diagnostics(
            logits, labels
        ),
        'cross_fit': cross_fit,
        'cross_fit_summaries': cross_fit_summaries,
        'selected_method': selected_method,
        'selected_value': selected_value,
        'selected_cross_fit': cross_fit_summaries.get(selected_method, {
            'accuracy': baseline_metrics['accuracy'],
            'mean_class_acc': baseline_metrics['mean_class_acc'],
            'macro_f1': baseline_metrics['macro_f1'],
            'class_acc': baseline_metrics['class_acc'],
        }),
        'selected_validation': selected_metrics,
        'selected_logit_margin_diagnostics': logit_margin_diagnostics(
            apply_calibration(logits, selected_method, selected_value, priors),
            labels,
        ),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(output)
    print(json.dumps({
        'selected_method': selected_method,
        'selected_value': selected_value,
        'baseline': baseline_metrics,
        'selected': selected_metrics,
    }))


if __name__ == '__main__':
    main()
