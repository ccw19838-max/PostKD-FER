#!/usr/bin/env python3
"""Evaluate one selected MFER checkpoint once on the official RAF-DB test set."""

import argparse
import csv
import hashlib
import json
import os
import sys
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data.dataset_rafdb_balanced import get_balanced_dataloader
from scripts.calibrate_mfer_logits import calibration_bias, load_calibration
from scripts.training.train_mfer_optimized import (
    create_model_from_config,
    configure_cuda_memory_limit,
    evaluate,
    load_checkpoint,
    metrics_to_json,
)


def read_json(path):
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint(run_dir, requested):
    if requested is not None:
        checkpoint = requested.resolve()
    else:
        checkpoint = run_dir / 'best_model.pth'
        if not checkpoint.is_file():
            checkpoint = run_dir / 'best_distilled_checkpoint.pth'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')
    return checkpoint


@torch.no_grad()
def evaluate_and_export(model, loader, dataset, device, num_classes,
                        predictions_path, logit_bias=None, tta=False):
    model.eval()
    total_loss = 0.0
    logits_batches, labels_list = [], []
    for batch in loader:
        images, labels = batch[:2]
        images = images.to(device, non_blocking=True)
        labels = torch.as_tensor(labels).to(device, non_blocking=True)
        logits = model(images, return_dict=True)['logits']
        if tta:
            # Test-time augmentation: average logits over the original and
            # horizontally flipped views (inference only).
            logits = 0.5 * (logits + model(
                torch.flip(images, dims=[3]), return_dict=True
            )['logits'])
        if logit_bias is not None:
            logits = logits + logit_bias.to(logits)
        total_loss += nn.functional.cross_entropy(logits, labels).item() * labels.numel()
        logits_batches.append(logits.float().cpu())
        labels_list.extend(labels.cpu().tolist())
    logits = torch.cat(logits_batches)
    probabilities = logits.softmax(dim=1)
    predictions = logits.argmax(dim=1).numpy()
    labels = np.asarray(labels_list, dtype=np.int64)
    if len(dataset.samples) != len(labels):
        raise RuntimeError('official prediction count differs from dataset')
    matrix = confusion_matrix(labels, predictions, labels=np.arange(num_classes))
    totals = matrix.sum(axis=1)
    class_accuracy = np.divide(
        matrix.diagonal(), totals,
        out=np.zeros(num_classes, dtype=np.float64), where=totals > 0,
    ) * 100.0
    metrics = {
        'loss': total_loss / len(labels),
        'accuracy': float(100.0 * np.mean(predictions == labels)),
        'mean_class_acc': float(class_accuracy.mean()),
        'macro_f1': float(100.0 * f1_score(
            labels, predictions, labels=np.arange(num_classes),
            average='macro', zero_division=0,
        )),
        'class_acc': class_accuracy,
        'confusion_matrix': matrix,
    }
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['sample_id', 'true_label', 'predicted_label']
    fields += [f'logit_{index}' for index in range(num_classes)]
    fields += [f'probability_{index}' for index in range(num_classes)]
    with predictions_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, ((sample_path, _), target, prediction) in enumerate(zip(
                dataset.samples, labels.tolist(), predictions.tolist())):
            row = {
                'sample_id': Path(sample_path).name,
                'true_label': target,
                'predicted_label': prediction,
            }
            row.update({
                f'logit_{class_index}': float(logits[index, class_index])
                for class_index in range(num_classes)
            })
            row.update({
                f'probability_{class_index}': float(
                    probabilities[index, class_index]
                ) for class_index in range(num_classes)
            })
            writer.writerow(row)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=PROJECT_ROOT / 'data' / 'RAF-DB')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.75)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--predictions-output', type=Path)
    parser.add_argument(
        '--tta', action='store_true',
        help='test-time augmentation: average logits over the original and '
             'horizontally flipped views (inference only, no training impact)',
    )
    parser.add_argument(
        '--use-checkpoint-config', action='store_true',
        help=(
            'merge checkpoint-embedded args over run_config.json; intended '
            'for explicitly quarantined legacy config collisions'
        ),
    )
    parser.add_argument(
        '--calibration', type=Path,
        help='optional validation-fitted calibration JSON; SHA is verified',
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    output_path = args.output.resolve()
    predictions_path = (
        args.predictions_output.resolve() if args.predictions_output else None
    )
    if output_path.exists() and not args.force:
        raise FileExistsError(
            f'official test output already exists: {output_path}; '
            'refusing a second test evaluation without --force'
        )
    if predictions_path is not None and predictions_path.exists() and not args.force:
        raise FileExistsError(
            f'official prediction output already exists: {predictions_path}'
        )
    config_path = run_dir / 'run_config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'run configuration not found: {config_path}')
    config = read_json(config_path)
    actual_label_sha256 = sha256(args.data_dir.resolve() / 'EmoLabel' / 'list_patition_label.txt')
    if config.get('label_file_sha256') not in {None, actual_label_sha256}:
        raise RuntimeError('RAF official label file changed after training')
    status_path = run_dir / 'training_status.json'
    if status_path.is_file():
        status = read_json(status_path)
        if status.get('status') not in {'completed', 'early_stopped'}:
            raise RuntimeError(
                f'official test requires successful training; status={status.get("status")}'
            )
    checkpoint_path = resolve_checkpoint(run_dir, args.checkpoint)

    memory_args = Namespace(
        cuda_memory_fraction=args.cuda_memory_fraction,
        effective_cuda_memory_fraction=0.0,
        cuda_total_mib=0.0,
        cuda_preexisting_used_mib=0.0,
    )
    configure_cuda_memory_limit(memory_args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = load_checkpoint(checkpoint_path, device)
    reconstruction_config = dict(config)
    reconstruction_source = 'run_config.json'
    if args.use_checkpoint_config:
        checkpoint_config = checkpoint.get('args')
        if not isinstance(checkpoint_config, dict):
            raise RuntimeError(
                '--use-checkpoint-config requested but checkpoint args '
                'are unavailable'
            )
        reconstruction_config.update(checkpoint_config)
        reconstruction_source = 'run_config.json+checkpoint.args'
    if (
        str(reconstruction_config.get('model_size', '')).startswith(
            'mobilenet_v3_'
        )
        or str(reconstruction_config.get('model_size', '')).startswith('timm_')
    ):
        reconstruction_config['pretrained_backbone'] = 'none'
    model = create_model_from_config(reconstruction_config).to(device)
    state_dict = checkpoint.get(
        'model_state_dict',
        checkpoint.get('ema_state_dict', checkpoint),
    )
    model.load_state_dict(state_dict, strict=True)

    calibration_payload = None
    logit_bias = None
    if args.calibration is not None:
        calibration_payload = load_calibration(args.calibration, checkpoint_path)
        logit_bias = calibration_bias(calibration_payload, device=device)

    test_loader, test_dataset = get_balanced_dataloader(
        str(args.data_dir.resolve()),
        phase='test',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        balance_method='none',
        adaptive_augment=False,
        val_ratio=float(config.get('val_ratio', 0.15)),
        split_seed=int(config.get('split_seed', 42)),
    )
    metrics = (
        evaluate_and_export(
            model, test_loader, test_dataset, device,
            int(config.get('num_classes', 7)), predictions_path,
            logit_bias=logit_bias, tta=args.tta,
        ) if predictions_path is not None else evaluate(
            model, test_loader, nn.CrossEntropyLoss(), device,
            int(config.get('num_classes', 7)), logit_bias=logit_bias,
            tta=args.tta,
        )
    )
    payload = {
        'evaluated_at': datetime.now().isoformat(timespec='seconds'),
        'protocol': 'official_rafdb_test_once_after_validation_selection',
        'tta': bool(args.tta),
        'run_dir': str(run_dir),
        'checkpoint': str(checkpoint_path),
        'checkpoint_sha256': sha256(checkpoint_path),
        'samples': len(test_dataset),
        'model_size': reconstruction_config.get('model_size', 'deep_b'),
        'reconstruction_config_source': reconstruction_source,
        'class_names': ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral'],
        'label_file_sha256': actual_label_sha256,
        'selection_metric': checkpoint.get('selection_metric', config.get('selection_metric')),
        'selected_epoch': int(checkpoint['epoch']) + 1 if 'epoch' in checkpoint else None,
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'calibration': calibration_payload,
        'metrics': metrics_to_json(metrics),
        'predictions_output': (
            str(predictions_path) if predictions_path is not None else None
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, output_path)
    print(json.dumps(payload['metrics'], ensure_ascii=True))


if __name__ == '__main__':
    main()
