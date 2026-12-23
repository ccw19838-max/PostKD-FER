"""Training loop for the corrected MFER model."""

import argparse
import csv
import copy
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torch.cuda.amp import GradScaler

from ..data.dataset_rafdb_balanced import get_balanced_dataloader
from ..models.model_mfer_optimized import (
    FP32_EDGE_BUDGET_BYTES,
    DSFLossOptimized,
    create_mfer_model,
)
from .semantic_mask_utils import (
    SemanticMaskMetricAccumulator,
    ValenceMetricAccumulator,
    cutmix_semantic_targets,
    mixup_semantic_targets,
    minority_boundary_loss,
    semantic_objective,
    semantic_training_schedule,
    semantic_targets_from_labels,
    unpack_batch,
    valence_training_schedule,
)


EMOTION_NAMES = [
    'Surprise', 'Fear', 'Disgust', 'Happiness',
    'Sadness', 'Anger', 'Neutral',
]
SEMANTIC_MASK_MODES = {'semantic', 'semantic_v3', 'semantic_v4'}


def parse_mask_region_dims(value):
    if isinstance(value, (tuple, list)):
        dimensions = tuple(int(item) for item in value)
    else:
        try:
            dimensions = tuple(
                int(item.strip()) for item in str(value).split(',')
            )
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                'mask region dims must be comma-separated integers'
            ) from exc
    if len(dimensions) != 3 or any(dimension <= 0 for dimension in dimensions):
        raise argparse.ArgumentTypeError(
            'mask region dims must contain three positive integers'
        )
    return dimensions


def parse_float_list(value):
    """Parse a non-empty comma-separated float list or saved JSON list."""
    if isinstance(value, (tuple, list)):
        values = tuple(float(item) for item in value)
    else:
        try:
            values = tuple(
                float(item.strip()) for item in str(value).split(',')
                if item.strip()
            )
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                'value must be a comma-separated float list'
            ) from exc
    if not values:
        raise argparse.ArgumentTypeError('float list cannot be empty')
    return values


class FocalLoss(nn.Module):
    """Focal loss with target probability separated from smoothed CE."""

    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        base_loss = F.cross_entropy(
            inputs,
            targets,
            reduction='none',
            label_smoothing=self.label_smoothing,
        )
        target_probability = F.softmax(inputs, dim=1).gather(
            1, targets.unsqueeze(1)
        ).squeeze(1)
        loss = (1.0 - target_probability).pow(self.gamma) * base_loss
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


# Backward-compatible name for external imports.
FocalLossAggressive = FocalLoss


class LogitAdjustedCrossEntropy(nn.Module):
    """Cross entropy with training-prior adjustment for long-tailed data."""

    def __init__(self, class_counts, tau=1.0, label_smoothing=0.0):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        if counts.ndim != 1 or torch.any(counts <= 0):
            raise ValueError('class_counts must be a positive 1D sequence')
        priors = counts / counts.sum()
        self.register_buffer('logit_bias', tau * priors.log())
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        return F.cross_entropy(
            inputs + self.logit_bias,
            targets,
            label_smoothing=self.label_smoothing,
        )


class LDAMLoss(nn.Module):
    """Label-distribution-aware margin loss for imbalanced recognition."""

    def __init__(self, class_counts, max_margin=0.5, scale=30.0,
                 label_smoothing=0.0):
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        if counts.ndim != 1 or torch.any(counts <= 0):
            raise ValueError('class_counts must be a positive 1D sequence')
        margins = counts.pow(-0.25)
        margins = margins * (max_margin / margins.max())
        self.register_buffer('margins', margins)
        self.scale = scale
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        adjusted = inputs.clone()
        row_indices = torch.arange(inputs.size(0), device=inputs.device)
        adjusted[row_indices, targets] -= self.margins[targets]
        return F.cross_entropy(
            self.scale * adjusted,
            targets,
            label_smoothing=self.label_smoothing,
        )


def mixup_data(images, labels, alpha=0.2, semantic_targets=None):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(images.size(0), device=images.device)
    mixed_images = lam * images + (1.0 - lam) * images[index]
    output = (mixed_images, labels, labels[index], lam)
    if semantic_targets is not None:
        output = output + (
            mixup_semantic_targets(semantic_targets, index, lam),
        )
    return output


def mixup_criterion(criterion, predictions, labels_a, labels_b, lam):
    return (
        lam * criterion(predictions, labels_a)
        + (1.0 - lam) * criterion(predictions, labels_b)
    )


def rand_bbox(size, lam):
    _, _, height, width = size
    cut_ratio = np.sqrt(1.0 - lam)
    cut_width = int(width * cut_ratio)
    cut_height = int(height * cut_ratio)
    center_x = np.random.randint(width)
    center_y = np.random.randint(height)
    x1 = np.clip(center_x - cut_width // 2, 0, width)
    y1 = np.clip(center_y - cut_height // 2, 0, height)
    x2 = np.clip(center_x + cut_width // 2, 0, width)
    y2 = np.clip(center_y + cut_height // 2, 0, height)
    return x1, y1, x2, y2


def cutmix_data(images, labels, alpha=1.0, semantic_targets=None):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(images.size(0), device=images.device)
    x1, y1, x2, y2 = rand_bbox(images.size(), lam)
    mixed_images = images.clone()
    mixed_images[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]
    area = (x2 - x1) * (y2 - y1)
    lam = 1.0 - area / (images.size(-1) * images.size(-2))
    output = (mixed_images, labels, labels[index], lam)
    if semantic_targets is not None:
        output = output + (
            cutmix_semantic_targets(
                semantic_targets, index, (x1, y1, x2, y2)
            ),
        )
    return output


def progressive_mixcut_schedule(args):
    """Warm in MixCut, hold it, then taper it during long training."""
    mixup_probability = args.mixup_prob
    cutmix_probability = args.cutmix_prob
    mixup_alpha = args.mixup_alpha
    cutmix_alpha = args.cutmix_alpha
    if not getattr(args, 'progressive_mixcut', False):
        return (
            mixup_probability, cutmix_probability,
            mixup_alpha, cutmix_alpha,
        )
    if getattr(args, 'valence_schedule', 'legacy') == 'stable300':
        epoch = int(getattr(args, 'training_epoch_index', 0)) + 1
        if epoch <= 10:
            strength = 0.0
        elif epoch <= 40:
            strength = (epoch - 10) / 30.0
        elif epoch <= 210:
            strength = 1.0
        elif epoch <= 270:
            strength = 1.0 - 0.8 * (epoch - 210) / 60.0
        else:
            strength = 0.0
        strength = min(1.0, max(0.0, strength))
        return (
            mixup_probability * strength,
            cutmix_probability * strength,
            mixup_alpha,
            cutmix_alpha,
        )
    if getattr(args, 'mask_schedule', 'legacy') == 'stable300':
        epoch = int(getattr(args, 'training_epoch_index', 0)) + 1
        if epoch <= 20:
            strength = 0.0
        elif epoch <= 60:
            strength = (epoch - 20) / 40.0
        elif epoch <= 210:
            strength = 1.0
        elif epoch <= 270:
            strength = 1.0 - 0.8 * (epoch - 210) / 60.0
        else:
            strength = 0.0
        strength = min(1.0, max(0.0, strength))
        return (
            mixup_probability * strength,
            cutmix_probability * strength,
            mixup_alpha,
            cutmix_alpha,
        )
    progress = getattr(args, 'training_epoch_index', 0) / max(
        1, args.epochs - 1
    )
    if progress < 0.10:
        strength = progress / 0.10
    elif progress <= 0.70:
        strength = 1.0
    else:
        strength = max(0.40, 1.0 - 0.60 * (progress - 0.70) / 0.30)
    return (
        mixup_probability * strength,
        cutmix_probability * strength,
        max(0.05, mixup_alpha * (0.5 + 0.5 * strength)),
        max(0.1, cutmix_alpha * (0.5 + 0.5 * strength)),
    )


def clip_model_gradients(model, max_norm):
    """Clip isolated Mask parameters without rescaling shared gradients."""
    adapter = getattr(model, 'semantic_mask_adapter', None)
    if adapter is None or getattr(adapter, 'gradient_mode', None) != 'isolated':
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    adapter_parameters = list(adapter.parameters())
    adapter_ids = {id(parameter) for parameter in adapter_parameters}
    shared_parameters = [
        parameter for parameter in model.parameters()
        if id(parameter) not in adapter_ids
    ]
    shared_norm = torch.nn.utils.clip_grad_norm_(shared_parameters, max_norm)
    adapter_norm = torch.nn.utils.clip_grad_norm_(adapter_parameters, max_norm)
    return torch.sqrt(shared_norm.float().square() + adapter_norm.float().square())


def save_state_dict_only(model, output_path, enforce_edge_budget=False):
    state_dict = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }
    torch.save(state_dict, output_path)
    file_size = os.path.getsize(output_path)
    if enforce_edge_budget and file_size > FP32_EDGE_BUDGET_BYTES:
        raise RuntimeError(
            f"edge deployment weights exceed 5MB: "
            f"{file_size / 1024 / 1024:.2f}MB"
        )
    return file_size


def save_checkpoint_atomic(payload, output_path):
    """Replace a checkpoint only after the new file is fully written."""
    output_path = Path(output_path)
    temporary_path = output_path.with_suffix(output_path.suffix + '.tmp')
    torch.save(payload, temporary_path)
    os.replace(temporary_path, output_path)


def write_training_status(args, status, **details):
    """Persist completion state independently of checkpoint-selection metrics."""
    directory = Path(args.save_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'training_status.json'
    previous = {}
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding='utf-8'))
        except (ValueError, OSError):
            pass
    payload = {
        **previous,
        'status': status,
        'updated_at': datetime.now().isoformat(timespec='seconds'),
        'requested_epochs': int(args.epochs),
        'completed_epochs': previous.get('completed_epochs', 0),
        'official_test_evaluated_during_training': False,
        **details,
    }
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def validate_resume_configuration(args, saved_args):
    """Resume the same experiment instead of silently changing its protocol."""
    keys = (
        'dataset', 'model_size', 'num_classes', 'use_msc', 'mask_mode',
        'pretrained_backbone', 'seed', 'split_seed', 'val_ratio',
        'split_manifest_sha256', 'batch_size', 'gradient_accumulation_steps',
        'num_workers', 'deterministic', 'aux_loss_weight', 'balance_mix_ratio',
        'adaptive_augment', 'minority_augmentation', 'grad_clip',
        'epochs', 'optimizer', 'lr', 'max_lr', 'lr_scheduler', 'warmup_epochs',
        'weight_decay', 'freeze_backbone_epochs', 'backbone_lr_multiplier',
        'use_ema', 'ema_decay', 'selection_metric', 'selection_accuracy_floor',
        'teacher_mode', 'temperature', 'hard_label_weight', 'logit_kd_weight',
        'branch_kd_weight', 'logit_kd_mode', 'classification_loss',
        'label_smoothing', 'dropout', 'drop_path_rate', 'balance_method',
        'use_mixup', 'mixup_alpha', 'mixup_prob', 'use_cutmix', 'cutmix_alpha',
        'cutmix_prob', 'use_randaugment', 'randaugment_n', 'randaugment_m',
        'random_erasing_prob', 'swa_start_epoch', 'swa_lr',
    )
    current = vars(args)
    changes = {
        key: (saved_args[key], current[key]) for key in keys
        if key in saved_args and key in current and saved_args[key] != current[key]
    }
    if changes:
        raise ValueError(f'resume changes experiment configuration: {changes}')


def record_raf_partition(args, train_dataset, val_dataset, output_directory):
    """Store the actual sample identities; a random seed alone is not a split."""
    def entries(dataset):
        return [{'sample_id': Path(path).name, 'label': int(label)}
                for path, label in dataset.samples]
    payload = {
        'schema': 'postkd.raf-training-partition.v1',
        'split_seed': int(args.split_seed),
        'val_ratio': float(args.val_ratio),
        'label_file_sha256': file_sha256(
            Path(args.data_dir) / 'EmoLabel' / 'list_patition_label.txt'),
        'train': entries(train_dataset),
        'validation': entries(val_dataset),
        'official_test_used_for_student_training_or_selection': False,
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=True)
    path = Path(output_directory) / 'data_split.json'
    if args.resume and path.is_file() and path.read_text(encoding='utf-8') != serialized:
        raise RuntimeError('RAF partition or labels changed since the saved run')
    serialized_bytes = serialized.encode('utf-8')
    path.write_bytes(serialized_bytes)
    args.data_split_sha256 = hashlib.sha256(serialized_bytes).hexdigest()
    args.label_file_sha256 = payload['label_file_sha256']


def run_with_training_status(args, train_function):
    """Record failures/interruption; a health stop is never a successful run."""
    if args.resume:
        checkpoint = load_checkpoint(args.resume, torch.device('cpu'))
        validate_resume_configuration(args, checkpoint.get('args', {}))
        if Path(args.resume).resolve().parent != Path(args.save_dir).resolve():
            raise ValueError('resume must use the original run directory to preserve best models and history')
        completed_epochs = int(checkpoint.get('epoch', -1)) + 1
        del checkpoint
    else:
        if (Path(args.save_dir) / 'run_config.json').is_file():
            raise FileExistsError('run already exists; use --resume with last_model.pth or a new save directory')
        completed_epochs = 0
    write_training_status(args, 'running', completed_epochs=completed_epochs,
                          error=None, resumed=bool(args.resume))
    try:
        train_function(args)
    except BaseException as exc:
        path = Path(args.save_dir) / 'training_status.json'
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous.get('status') != 'health_stopped':
            write_training_status(
                args, 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                error=f'{type(exc).__name__}: {exc}',
            )
        raise


def load_checkpoint(path, device):
    """Load checkpoints created by this project across PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def warm_start_semantic_v4(model, checkpoint_path, device):
    """Load a semantic parent while allowing only new valence state keys."""
    if getattr(model, 'mask_mode', None) != 'semantic_v4':
        raise RuntimeError('--init-from is only supported by semantic_v4')
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'parent checkpoint not found: {checkpoint_path}')
    checkpoint = load_checkpoint(checkpoint_path, device)
    if isinstance(checkpoint, dict):
        state = checkpoint.get(
            'model_state_dict', checkpoint.get('state_dict', checkpoint)
        )
    else:
        state = checkpoint
    state = {
        key[7:] if key.startswith('module.') else key: value
        for key, value in state.items()
    }
    incompatible = model.load_state_dict(state, strict=False)
    invalid_missing = [
        key for key in incompatible.missing_keys
        if not key.startswith('semantic_mask_adapter.valence_')
    ]
    if invalid_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            'Mask-V4 parent checkpoint is incompatible: '
            f'missing={invalid_missing}, unexpected={incompatible.unexpected_keys}'
        )
    if not incompatible.missing_keys:
        raise RuntimeError(
            'Mask-V4 warm-start expected new valence parameters to be missing'
        )
    return {
        'checkpoint': str(checkpoint_path),
        'checkpoint_sha256': file_sha256(checkpoint_path),
        'allowed_missing_prefix': 'semantic_mask_adapter.valence_',
        'missing_keys': list(incompatible.missing_keys),
    }


class ModelEMA:
    """Exponential moving average used for validation and model selection."""

    def __init__(self, model, decay=0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        ema_state = self.ema.state_dict()
        model_state = model.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if torch.is_floating_point(ema_value):
                ema_value.mul_(self.decay).add_(
                    model_value, alpha=1.0 - self.decay
                )
            else:
                ema_value.copy_(model_value)


def create_grad_scaler(enabled):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler('cuda')
    except (AttributeError, TypeError):
        return GradScaler()


def _apply_mixed_criterion(criterion, predictions, mixed, labels,
                           labels_a, labels_b, lam):
    if mixed:
        return mixup_criterion(
            criterion, predictions, labels_a, labels_b, lam
        )
    return criterion(predictions, labels)


def symmetric_kl_divergence(first_logits, second_logits):
    """Symmetric batch-mean KL used by R-Drop."""
    first_log_prob = F.log_softmax(first_logits, dim=1)
    second_log_prob = F.log_softmax(second_logits, dim=1)
    first_prob = first_log_prob.exp()
    second_prob = second_log_prob.exp()
    first_to_second = (
        first_prob * (first_log_prob - second_log_prob)
    ).sum(dim=1).mean()
    second_to_first = (
        second_prob * (second_log_prob - first_log_prob)
    ).sum(dim=1).mean()
    return 0.5 * (first_to_second + second_to_first)


def _classification_output_loss(model_output, criterion, mixed, labels,
                                labels_a, labels_b, lam,
                                auxiliary_weight):
    logits = model_output['logits']
    loss = _apply_mixed_criterion(
        criterion, logits, mixed, labels, labels_a, labels_b, lam
    )
    scale_logits = model_output['scale_logits']
    if auxiliary_weight > 0 and scale_logits:
        auxiliary_loss = sum(
            _apply_mixed_criterion(
                criterion,
                scale_output,
                mixed,
                labels,
                labels_a,
                labels_b,
                lam,
            )
            for scale_output in scale_logits
        ) / len(scale_logits)
        loss = loss + auxiliary_weight * auxiliary_loss
    return loss


def train_epoch(model, train_loader, criterion, dsf_criterion, optimizer,
                device, scaler, args, scheduler=None, ema=None):
    model.train()
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0
    optimizer_steps = 0
    optimizer_attempts = 0
    gradient_norms = []
    amp_overflow_steps = 0
    accumulation_steps = args.gradient_accumulation_steps
    mask_totals = {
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
        'minority_boundary_loss': 0.0,
    }
    (
        effective_mixup_prob,
        effective_cutmix_prob,
        effective_mixup_alpha,
        effective_cutmix_alpha,
    ) = progressive_mixcut_schedule(args)
    optimizer.zero_grad(set_to_none=True)
    needs_valence_flip = (
        args.mask_mode == 'semantic_v4'
        and valence_training_schedule(args)['consistency_weight'] > 0.0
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
            raise RuntimeError('semantic mask training batch has no mask target')

        mixed = False
        labels_a = labels_b = None
        lam = 1.0
        augmentation_draw = np.random.rand()
        if args.use_cutmix and augmentation_draw < effective_cutmix_prob:
            mixed_output = cutmix_data(
                images, labels, effective_cutmix_alpha, semantic_targets
            )
            images, labels_a, labels_b, lam = mixed_output[:4]
            if semantic_targets is not None:
                semantic_targets = mixed_output[4]
            mixed = True
        elif (
            args.use_mixup
            and augmentation_draw < effective_cutmix_prob + effective_mixup_prob
        ):
            mixed_output = mixup_data(
                images, labels, effective_mixup_alpha, semantic_targets
            )
            images, labels_a, labels_b, lam = mixed_output[:4]
            if semantic_targets is not None:
                semantic_targets = mixed_output[4]
            mixed = True

        with torch.autocast(
            device_type=device.type,
            enabled=args.use_amp,
        ):
            token_keep_mask = (
                model.make_token_keep_mask(
                    labels,
                    labels_a if mixed else None,
                    labels_b if mixed else None,
                )
                if hasattr(model, 'make_token_keep_mask') else None
            )
            model_output = (
                model(
                    images, return_dict=True,
                    token_keep_mask=token_keep_mask,
                ) if token_keep_mask is not None else
                model(images, return_dict=True)
            )
            outputs = model_output['logits']
            features = model_output['features']
            scale_outputs = model_output['scale_logits']

            loss = _classification_output_loss(
                model_output,
                criterion,
                mixed,
                labels,
                labels_a,
                labels_b,
                lam,
                args.aux_loss_weight,
            )
            boundary_loss = outputs.new_zeros(())
            if args.boundary_loss_weight > 0.0 and not mixed:
                boundary_loss = minority_boundary_loss(
                    outputs, labels,
                    margin_fear=args.boundary_margin_fear,
                    margin_disgust=args.boundary_margin_disgust,
                )
            mask_totals['minority_boundary_loss'] += float(
                boundary_loss.detach()
            )

            if args.use_rdrop:
                repeated_output = (
                    model(
                        images, return_dict=True,
                        token_keep_mask=token_keep_mask,
                    ) if token_keep_mask is not None else
                    model(images, return_dict=True)
                )
                repeated_loss = _classification_output_loss(
                    repeated_output,
                    criterion,
                    mixed,
                    labels,
                    labels_a,
                    labels_b,
                    lam,
                    args.aux_loss_weight,
                )
                loss = 0.5 * (loss + repeated_loss)
                loss = loss + args.rdrop_weight * symmetric_kl_divergence(
                    outputs, repeated_output['logits']
                )
            loss = loss + args.boundary_loss_weight * boundary_loss

            if dsf_criterion is not None and not mixed:
                loss = loss + args.dsf_weight * dsf_criterion(
                    features, labels
                )

            flipped_output = None
            if args.use_eac or needs_valence_flip:
                attention_maps = model_output.get('attention_maps')
                if args.use_eac and attention_maps is None:
                    raise RuntimeError('EAC requires class attention maps')
                flipped_images = torch.flip(images, dims=(-1,))
                flipped_output = (
                    model(
                        flipped_images, return_dict=True,
                        token_keep_mask=token_keep_mask,
                    ) if token_keep_mask is not None else
                    model(flipped_images, return_dict=True)
                )
                if args.use_eac:
                    flipped_maps = flipped_output.get('attention_maps')
                    if flipped_maps is None:
                        raise RuntimeError(
                            'EAC flipped view did not return attention maps'
                        )
                    consistency_loss = F.mse_loss(
                        attention_maps,
                        torch.flip(flipped_maps, dims=(-1,)),
                    )
                    loss = loss + args.eac_weight * consistency_loss

            if args.mask_mode in SEMANTIC_MASK_MODES:
                mask_loss, mask_components = semantic_objective(
                    model,
                    model_output,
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
                for name, value in mask_components.items():
                    mask_totals[name] += float(value.detach())

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite loss at micro-batch {batch_index + 1}"
            )
        total_loss += loss.detach().item()

        group_start = (batch_index // accumulation_steps) * accumulation_steps
        group_size = min(
            accumulation_steps,
            len(train_loader) - group_start,
        )
        backward_loss = loss / group_size
        if scaler is not None:
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()

        should_step = (
            (batch_index + 1) % accumulation_steps == 0
            or batch_index + 1 == len(train_loader)
        )
        if should_step:
            optimizer_attempts += 1
            if scaler is not None:
                scaler.unscale_(optimizer)
            gradient_norm = clip_model_gradients(model, args.grad_clip)
            gradient_norm_value = float(gradient_norm.detach().cpu())
            if not math.isfinite(gradient_norm_value):
                if scaler is None:
                    raise FloatingPointError(
                        f"non-finite gradient norm at optimizer step "
                        f"{optimizer_steps + 1}"
                    )
                amp_overflow_steps += 1
            else:
                gradient_norms.append(gradient_norm_value)

            step_applied = math.isfinite(gradient_norm_value)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step_applied:
                optimizer_steps += 1

            if step_applied and ema is not None:
                ema.update(model)
            if step_applied and args.lr_scheduler == 'one_cycle':
                scheduler.step()

        predictions = outputs.argmax(dim=1)
        if mixed:
            total_correct += (
                lam * predictions.eq(labels_a).sum().item()
                + (1.0 - lam) * predictions.eq(labels_b).sum().item()
            )
        else:
            total_correct += predictions.eq(labels).sum().item()
        total_samples += labels.size(0)

    if optimizer_attempts > 0 and optimizer_steps == 0:
        raise FloatingPointError("all optimizer updates overflowed in this epoch")

    metrics = {
        'loss': total_loss / len(train_loader),
        'accuracy': (
            100.0 * total_correct / total_samples if total_samples else 0.0
        ),
        'optimizer_steps': optimizer_steps,
        'optimizer_attempts': optimizer_attempts,
        'mean_gradient_norm': (
            float(np.mean(gradient_norms)) if gradient_norms else 0.0
        ),
        'max_gradient_norm': max(gradient_norms, default=0.0),
        'amp_overflow_steps': amp_overflow_steps,
        'effective_mixup_prob': effective_mixup_prob,
        'effective_cutmix_prob': effective_cutmix_prob,
        'effective_mixup_alpha': effective_mixup_alpha,
        'effective_cutmix_alpha': effective_cutmix_alpha,
    }
    if args.mask_mode in SEMANTIC_MASK_MODES:
        metrics.update({
            name: total / len(train_loader)
            for name, total in mask_totals.items()
        })
    return metrics


@torch.no_grad()
def evaluate(model, data_loader, criterion, device, num_classes,
             logit_bias=None, tta=False):
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []
    mask_metrics = None
    valence_metrics = None

    for batch in data_loader:
        images, labels, semantic_masks = unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        model_output = model(images, return_dict=True)
        outputs = model_output['logits']
        if logit_bias is not None:
            outputs = outputs + logit_bias.to(
                device=outputs.device, dtype=outputs.dtype
            )
        if tta:
            # Test-time augmentation: average logits over the original and
            # horizontally flipped views (inference only, no training impact).
            flipped_output = model(
                torch.flip(images, dims=[3]), return_dict=True
            )['logits']
            if logit_bias is not None:
                flipped_output = flipped_output + logit_bias.to(
                    device=flipped_output.device, dtype=flipped_output.dtype
                )
            outputs = 0.5 * (outputs + flipped_output)
        total_loss += criterion(outputs, labels).item() * labels.numel()
        all_predictions.extend(outputs.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        if semantic_masks is not None:
            semantic_logits = model_output.get('semantic_mask_logits')
            if semantic_logits is None:
                raise RuntimeError('mask targets provided to a model without Mask Head')
            if mask_metrics is None:
                mask_metrics = SemanticMaskMetricAccumulator()
            targets = semantic_targets_from_labels(
                semantic_masks.to(device, non_blocking=True)
            )
            mask_metrics.update(semantic_logits, targets)
        if getattr(model, 'mask_mode', 'none') == 'semantic_v4':
            if valence_metrics is None:
                valence_metrics = ValenceMetricAccumulator(
                    getattr(model.semantic_mask_adapter, 'valence_topk_ratio', 0.25)
                )
            valence_metrics.update(
                model_output['valence_logits'],
                model_output['valence_mask_probabilities'],
                model_output['semantic_mask_probabilities'],
                labels,
            )

    labels_array = np.asarray(all_labels)
    predictions_array = np.asarray(all_predictions)
    class_ids = np.arange(num_classes)
    matrix = confusion_matrix(
        labels_array,
        predictions_array,
        labels=class_ids,
    )
    class_totals = matrix.sum(axis=1)
    class_accuracy = np.divide(
        matrix.diagonal(),
        class_totals,
        out=np.zeros(num_classes, dtype=np.float64),
        where=class_totals > 0,
    ) * 100.0

    metrics = {
        'loss': total_loss / len(all_labels),
        'accuracy': float(100.0 * np.mean(predictions_array == labels_array)),
        'mean_class_acc': float(class_accuracy.mean()),
        'macro_f1': 100.0 * f1_score(
            labels_array,
            predictions_array,
            labels=class_ids,
            average='macro',
            zero_division=0,
        ),
        'class_acc': class_accuracy,
        'confusion_matrix': matrix,
    }
    if mask_metrics is not None:
        metrics.update(mask_metrics.compute())
    if valence_metrics is not None:
        metrics.update(valence_metrics.compute())
    return metrics


class ExperimentLogger:
    def __init__(self, save_dir, exp_name):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.save_dir / f"{exp_name}_{timestamp}.log"
        self.epoch_metrics_file = self.save_dir / 'epoch_metrics.csv'
        self.health_file = self.save_dir / 'health_checks.jsonl'
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_mean_acc': [],
            'val_macro_f1': [],
            'val_class_acc': [],
            'val_mask_mouth_dice': [],
            'val_mask_upper_face_dice': [],
            'val_mask_max_foreground_area_deviation': [],
            'val_valence_accuracy': [],
            'val_valence_positive_accuracy': [],
            'val_valence_negative_accuracy': [],
            'val_valence_response_area': [],
            'val_valence_area_relative_deviation': [],
        }

    def log(self, message):
        log_message = (
            f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        )
        print(log_message)
        with self.log_file.open('a', encoding='utf-8') as handle:
            handle.write(log_message + '\n')

    def update(self, train_metrics, val_metrics):
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['train_acc'].append(train_metrics['accuracy'])
        self.history['val_loss'].append(val_metrics['loss'])
        self.history['val_acc'].append(val_metrics['accuracy'])
        self.history['val_mean_acc'].append(val_metrics['mean_class_acc'])
        self.history['val_macro_f1'].append(val_metrics['macro_f1'])
        self.history['val_class_acc'].append(
            val_metrics['class_acc'].tolist()
        )
        self.history['val_mask_mouth_dice'].append(
            val_metrics.get('mask_mouth_dice')
        )
        self.history['val_mask_upper_face_dice'].append(
            val_metrics.get('mask_upper_face_dice')
        )
        self.history['val_mask_max_foreground_area_deviation'].append(
            val_metrics.get('mask_max_foreground_area_deviation')
        )
        for name in (
            'valence_accuracy', 'valence_positive_accuracy',
            'valence_negative_accuracy', 'valence_response_area',
            'valence_area_relative_deviation',
        ):
            self.history[f'val_{name}'].append(val_metrics.get(name))

    def save_history(self):
        history_file = self.save_dir / 'training_history.json'
        with history_file.open('w', encoding='utf-8') as handle:
            json.dump(self.history, handle, indent=2)

    def restore_history(self, completed_epochs, checkpoint_history=None):
        history_file = self.save_dir / 'training_history.json'
        if isinstance(checkpoint_history, dict):
            restored = checkpoint_history
        else:
            if not history_file.is_file():
                raise FileNotFoundError('resume history is missing from the checkpoint and run directory')
            with history_file.open('r', encoding='utf-8') as handle:
                restored = json.load(handle)
        if len(restored.get('val_acc', [])) < completed_epochs:
            raise RuntimeError('resume history is shorter than the checkpoint epoch')
        for key in self.history:
            values = restored.get(key)
            if isinstance(values, list):
                self.history[key] = values[:completed_epochs]
        self.save_history()
        # A crash may happen after appending a row but before committing the
        # checkpoint. Remove those uncommitted rows before resuming the epoch.
        for filename in ('epoch_metrics.csv', 'distillation_metrics.csv'):
            path = self.save_dir / filename
            if not path.is_file():
                continue
            with path.open('r', encoding='utf-8', newline='') as handle:
                reader = csv.DictReader(handle)
                fieldnames = reader.fieldnames
                rows = [row for row in reader if int(row['epoch']) <= completed_epochs]
            if fieldnames:
                temporary = path.with_suffix('.csv.tmp')
                with temporary.open('w', encoding='utf-8', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(rows)
                os.replace(temporary, path)

    def save_epoch_record(self, epoch, elapsed_seconds, learning_rate,
                          train_metrics, val_metrics, memory_stats,
                          best_score, is_best, patience_counter,
                          scaler_scale):
        record = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'epoch': epoch,
            'elapsed_seconds': round(elapsed_seconds, 3),
            'learning_rate': learning_rate,
            'train_loss': train_metrics['loss'],
            'train_accuracy': train_metrics['accuracy'],
            'optimizer_steps': train_metrics['optimizer_steps'],
            'optimizer_attempts': train_metrics['optimizer_attempts'],
            'amp_overflow_steps': train_metrics['amp_overflow_steps'],
            'effective_mixup_prob': train_metrics.get(
                'effective_mixup_prob', 0.0
            ),
            'effective_cutmix_prob': train_metrics.get(
                'effective_cutmix_prob', 0.0
            ),
            'effective_mixup_alpha': train_metrics.get(
                'effective_mixup_alpha', 0.0
            ),
            'effective_cutmix_alpha': train_metrics.get(
                'effective_cutmix_alpha', 0.0
            ),
            'mean_gradient_norm': train_metrics['mean_gradient_norm'],
            'max_gradient_norm': train_metrics['max_gradient_norm'],
            'val_loss': val_metrics['loss'],
            'val_accuracy': val_metrics['accuracy'],
            'val_mean_class_accuracy': val_metrics['mean_class_acc'],
            'val_macro_f1': val_metrics['macro_f1'],
            'best_score': best_score,
            'is_best': int(is_best),
            'patience_counter': patience_counter,
            'cuda_peak_mib': memory_stats.get('peak_mib', 0.0),
            'cuda_allocated_mib': memory_stats.get('allocated_mib', 0.0),
            'cuda_reserved_mib': memory_stats.get('reserved_mib', 0.0),
            'amp_scaler_scale': scaler_scale,
            'confusion_matrix': json.dumps(
                val_metrics['confusion_matrix'].tolist(),
                separators=(',', ':'),
            ),
        }
        for name, accuracy in zip(EMOTION_NAMES, val_metrics['class_acc']):
            record[f'class_acc_{name.lower()}'] = float(accuracy)
        for name in (
            'mask_mouth_dice', 'mask_upper_face_dice',
            'mask_max_foreground_area_deviation',
            'valence_accuracy', 'valence_positive_accuracy',
            'valence_negative_accuracy', 'valence_response_area',
            'valence_area_relative_deviation',
        ):
            if name in val_metrics:
                record[f'val_{name}'] = float(val_metrics[name])
        for name in (
            'mask_soft_ce', 'mask_dice_loss',
            'mask_ebst_consistency', 'mask_flip_loss',
            'mask_fusion_strength', 'mask_effective_ce_weight',
            'mask_effective_dice_weight',
            'mask_effective_consistency_weight',
            'valence_classification_loss', 'valence_consistency_loss',
            'valence_area_loss', 'valence_fusion_strength',
            'minority_boundary_loss',
        ):
            if name in train_metrics:
                record[f'train_{name}'] = float(train_metrics[name])

        write_header = (
            not self.epoch_metrics_file.exists()
            or self.epoch_metrics_file.stat().st_size == 0
        )
        with self.epoch_metrics_file.open(
                'a', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def save_health_record(self, record):
        with self.health_file.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + '\n')


@torch.no_grad()
def parameter_statistics(model):
    parameter_count = 0
    nonfinite_count = 0
    squared_sum = 0.0
    maximum_absolute = 0.0
    for parameter in model.parameters():
        values = parameter.detach()
        parameter_count += values.numel()
        finite_mask = torch.isfinite(values)
        nonfinite_count += int((~finite_mask).sum().item())
        if finite_mask.any():
            finite_values = values[finite_mask].float()
            squared_sum += float(finite_values.square().sum().item())
            maximum_absolute = max(
                maximum_absolute,
                float(finite_values.abs().max().item()),
            )
    l2_norm = math.sqrt(max(0.0, squared_sum))
    return {
        'parameter_count': parameter_count,
        'nonfinite_parameter_count': nonfinite_count,
        'parameter_l2_norm': l2_norm,
        'parameter_rms': (
            l2_norm / math.sqrt(parameter_count) if parameter_count else 0.0
        ),
        'parameter_max_abs': maximum_absolute,
    }


def evaluate_training_health(model, logger, epoch, args, train_metrics):
    """Return a recorded decision at each configured health checkpoint."""
    if epoch % args.health_check_interval != 0:
        return None

    stats = parameter_statistics(model)
    history = logger.history
    window = min(args.health_window, len(history['val_acc']))
    recent_train_acc = float(np.mean(history['train_acc'][-window:]))
    recent_val_acc = float(np.mean(history['val_acc'][-window:]))
    recent_gap = recent_train_acc - recent_val_acc
    best_val_mca = max(history['val_mean_acc'])
    best_val_macro_f1 = max(history['val_macro_f1'])

    plateau_window = min(
        args.health_plateau_window,
        len(history['val_mean_acc']),
    )
    recent_best_mca = max(history['val_mean_acc'][-plateau_window:])
    earlier_values = history['val_mean_acc'][:-plateau_window]
    earlier_best_mca = max(earlier_values) if earlier_values else 0.0
    plateau_improvement = recent_best_mca - earlier_best_mca

    reasons = []
    if stats['nonfinite_parameter_count'] > 0:
        reasons.append('nonfinite_parameters')
    if stats['parameter_l2_norm'] <= 1e-8:
        reasons.append('collapsed_parameter_norm')
    if stats['parameter_max_abs'] >= args.health_max_parameter_abs:
        reasons.append('exploding_parameter_magnitude')
    if best_val_mca < args.health_min_mca:
        reasons.append('mean_class_accuracy_below_minimum')
    if best_val_macro_f1 < args.health_min_macro_f1:
        reasons.append('macro_f1_below_minimum')
    if (
        recent_gap >= args.health_overfit_gap
        and plateau_improvement < args.health_min_improvement
    ):
        reasons.append('overfit_gap_with_validation_plateau')

    record = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'epoch': epoch,
        **stats,
        'last_mean_gradient_norm': train_metrics['mean_gradient_norm'],
        'last_max_gradient_norm': train_metrics['max_gradient_norm'],
        'last_amp_overflow_steps': train_metrics['amp_overflow_steps'],
        'window': window,
        'recent_train_accuracy': recent_train_acc,
        'recent_val_accuracy': recent_val_acc,
        'recent_train_val_gap': recent_gap,
        'best_val_mean_class_accuracy': best_val_mca,
        'best_val_macro_f1': best_val_macro_f1,
        'plateau_window': plateau_window,
        'plateau_improvement': plateau_improvement,
        'action': 'stop' if reasons else 'continue',
        'reasons': reasons,
    }
    logger.save_health_record(record)
    return record


def seed_everything(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def configure_cuda_memory_limit(args):
    """Keep this process below the requested share of total CUDA memory."""
    args.effective_cuda_memory_fraction = 0.0
    args.cuda_total_mib = 0.0
    args.cuda_preexisting_used_mib = 0.0
    if not torch.cuda.is_available():
        return

    device_index = torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
    preexisting_bytes = total_bytes - free_bytes
    preexisting_fraction = preexisting_bytes / total_bytes
    safety_fraction = 0.02
    available_fraction = 0.80 - preexisting_fraction - safety_fraction
    if available_fraction <= 0.10:
        raise RuntimeError(
            "insufficient CUDA headroom to keep total memory use below 80%"
        )

    effective_fraction = min(
        args.cuda_memory_fraction,
        available_fraction,
    )
    torch.cuda.set_per_process_memory_fraction(
        effective_fraction,
        device_index,
    )
    args.effective_cuda_memory_fraction = effective_fraction
    args.cuda_total_mib = total_bytes / 1024 / 1024
    args.cuda_preexisting_used_mib = preexisting_bytes / 1024 / 1024


def build_optimizer(model, args, logger):
    if hasattr(model, 'backbone_parameters'):
        backbone_parameters = list(model.backbone_parameters())
        backbone_ids = {id(parameter) for parameter in backbone_parameters}
        head_parameters = [
            parameter for parameter in model.parameters()
            if id(parameter) not in backbone_ids
        ]
        parameter_groups = [
            {
                'params': backbone_parameters,
                'lr': args.lr * args.backbone_lr_multiplier,
                'lr_scale': args.backbone_lr_multiplier,
                'name': 'backbone',
            },
            {
                'params': head_parameters,
                'lr': args.lr,
                'lr_scale': 1.0,
                'name': 'head',
            },
        ]
    else:
        parameter_groups = model.parameters()

    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            parameter_groups, lr=args.lr, weight_decay=args.weight_decay
        )
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(
            parameter_groups, lr=args.lr, weight_decay=args.weight_decay
        )
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            parameter_groups,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=args.nesterov,
        )
    else:
        optimizer = torch.optim.RAdam(
            parameter_groups,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    if args.use_lookahead:
        try:
            from torch_optimizer import Lookahead
            optimizer = Lookahead(
                optimizer,
                k=args.lookahead_k,
                alpha=args.lookahead_alpha,
            )
        except ImportError:
            logger.log("torch_optimizer is unavailable; Lookahead disabled")
    return optimizer


def build_scheduler(optimizer, train_loader, args):
    effective_epochs = max(1, args.epochs - args.warmup_epochs)
    if args.lr_scheduler == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=effective_epochs, eta_min=1e-6
        )
    if args.lr_scheduler == 'cosine_warm_restarts':
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=args.T_0, T_mult=args.T_mult, eta_min=1e-6
        )
    if args.lr_scheduler == 'one_cycle':
        warmup_fraction = max(
            1.0 / args.epochs,
            args.warmup_epochs / args.epochs,
        )
        max_lr = [
            args.max_lr * group.get('lr_scale', 1.0)
            for group in optimizer.param_groups
        ]
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=args.epochs,
            steps_per_epoch=math.ceil(
                len(train_loader) / args.gradient_accumulation_steps
            ),
            pct_start=min(warmup_fraction, 0.9),
            div_factor=max(1.0, args.max_lr / args.lr),
        )
    if args.lr_scheduler == 'reduce_on_plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=args.plateau_factor,
            patience=args.plateau_patience,
        )
    if args.lr_scheduler == 'polynomial':
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda epoch: (
                1.0 - min(epoch, effective_epochs) / effective_epochs
            ) ** args.poly_power,
        )
    if args.lr_scheduler == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.step_size,
            gamma=args.step_gamma,
        )
    raise ValueError(f"unsupported scheduler: {args.lr_scheduler}")


def step_epoch_scheduler(scheduler, epoch, val_metrics, args):
    if args.lr_scheduler == 'one_cycle':
        return
    if epoch + 1 < args.warmup_epochs:
        return
    if args.lr_scheduler == 'reduce_on_plateau':
        scheduler.step(val_metrics[args.selection_metric])
    else:
        scheduler.step()


def checkpoint_selection_score(metrics, selection_metric, accuracy_floor=0.0):
    """Apply an optional validation Accuracy floor before metric ranking."""
    metric_value = float(metrics[selection_metric])
    if float(metrics['accuracy']) < float(accuracy_floor):
        return -1000.0 + metric_value
    return metric_value


def set_warmup_lr(optimizer, epoch, args):
    if args.lr_scheduler == 'one_cycle' or epoch >= args.warmup_epochs:
        return
    warmup_lr = args.lr * (epoch + 1) / max(1, args.warmup_epochs)
    for parameter_group in optimizer.param_groups:
        parameter_group['lr'] = warmup_lr * parameter_group.get('lr_scale', 1.0)


def metrics_to_json(metrics):
    payload = {
        'loss': float(metrics['loss']),
        'accuracy': float(metrics['accuracy']),
        'mean_class_acc': float(metrics['mean_class_acc']),
        'macro_f1': float(metrics['macro_f1']),
        'class_acc': metrics['class_acc'].tolist(),
        'confusion_matrix': metrics['confusion_matrix'].tolist(),
    }
    for name in (
        'mask_dice', 'mask_teacher_area', 'mask_predicted_area',
        'mask_area_relative_deviation',
    ):
        if name in metrics:
            payload[name] = metrics[name].tolist()
    for name in (
        'mask_mouth_dice', 'mask_upper_face_dice',
        'mask_max_foreground_area_deviation',
        'valence_accuracy', 'valence_positive_accuracy',
        'valence_negative_accuracy', 'valence_response_area',
        'valence_area_relative_deviation',
    ):
        if name in metrics:
            payload[name] = float(metrics[name])
    return payload


@torch.no_grad()
def save_semantic_mask_audit(model, data_loader, device, output_dir,
                             epoch, max_samples=16):
    """Save fixed validation examples with teacher and predicted overlays."""
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    palette = np.asarray([
        [0, 0, 0], [70, 170, 255], [90, 220, 120], [255, 80, 100],
    ], dtype=np.uint8)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    saved = 0
    for batch in data_loader:
        images, _labels, semantic_masks = unpack_batch(batch)
        if semantic_masks is None:
            raise RuntimeError('semantic mask audit requires validation targets')
        model_output = model(
            images.to(device, non_blocking=True), return_dict=True
        )
        logits = model_output.get('semantic_mask_logits')
        if logits is None:
            raise RuntimeError('semantic mask audit model has no Mask Head')
        predicted = F.interpolate(
            logits, size=images.shape[-2:], mode='bilinear',
            align_corners=False,
        ).argmax(dim=1).cpu().numpy().astype(np.uint8)
        class_maps = model_output.get('class_attention_maps')
        if class_maps is not None and saved == 0:
            maps = F.interpolate(
                class_maps[:1], size=images.shape[-2:], mode='bilinear',
                align_corners=False,
            )[0].cpu().numpy()
            for class_index, attention in enumerate(maps):
                normalized = attention - attention.min()
                normalized = normalized / max(float(normalized.max()), 1e-6)
                Image.fromarray((normalized * 255).astype(np.uint8)).save(
                    output_dir / f'class_attention_{class_index}.png'
                )
        local_maps = model_output.get('local_mask_logits') or []
        if local_maps and saved == 0:
            local = F.interpolate(
                local_maps[0][:1], size=images.shape[-2:], mode='bilinear',
                align_corners=False,
            )[0].softmax(dim=0)[1:].sum(dim=0).cpu().numpy()
            local = local - local.min()
            local = local / max(float(local.max()), 1e-6)
            Image.fromarray((local * 255).astype(np.uint8)).save(
                output_dir / 'local_mask_foreground.png'
            )
        valence_maps = model_output.get('valence_mask_probabilities')
        if valence_maps is not None and saved == 0:
            resized_valence = F.interpolate(
                valence_maps[:1], size=images.shape[-2:], mode='bilinear',
                align_corners=False,
            )[0].cpu().numpy()
            for name, valence_map in zip(
                    ('positive', 'negative'), resized_valence):
                normalized = valence_map - valence_map.min()
                normalized = normalized / max(float(normalized.max()), 1e-6)
                Image.fromarray((normalized * 255).astype(np.uint8)).save(
                    output_dir / f'valence_{name}_mask.png'
                )
        image_arrays = (
            (images.cpu() * std + mean).clamp(0, 1)
            .permute(0, 2, 3, 1).mul(255).byte().numpy()
        )
        teacher_arrays = semantic_masks.cpu().numpy().astype(np.uint8)
        for image_array, teacher, prediction in zip(
                image_arrays, teacher_arrays, predicted):
            valid = teacher != 255
            teacher_colors = np.zeros_like(image_array)
            teacher_colors[valid] = palette[teacher[valid]]
            predicted_colors = palette[prediction]
            source = Image.fromarray(image_array)
            teacher_overlay = Image.blend(
                source, Image.fromarray(teacher_colors), 0.45
            )
            prediction_overlay = Image.blend(
                source, Image.fromarray(predicted_colors), 0.45
            )
            canvas = Image.new('RGB', (source.width * 3, source.height))
            canvas.paste(source, (0, 0))
            canvas.paste(teacher_overlay, (source.width, 0))
            canvas.paste(prediction_overlay, (source.width * 2, 0))
            canvas.save(output_dir / f'sample_{saved:02d}.jpg', quality=92)
            saved += 1
            if saved >= max_samples:
                break
        if saved >= max_samples:
            break
    with (output_dir / 'manifest.json').open('w', encoding='utf-8') as handle:
        json.dump({
            'epoch': int(epoch),
            'samples': saved,
            'panels': ['image', 'teacher_mask', 'predicted_mask'],
            'classes': ['background', 'face', 'upper_face', 'mouth'],
            'class_attention_maps': bool(
                (output_dir / 'class_attention_0.png').is_file()
            ),
            'local_mask_map': bool(
                (output_dir / 'local_mask_foreground.png').is_file()
            ),
        }, handle, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description='Train corrected MFER')

    parser.add_argument('--data-dir', type=str, default=str(Path(__file__).resolve().parents[2] / 'data' / 'RAF-DB'))
    parser.add_argument('--num-classes', type=int, default=7)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--split-manifest', type=str)
    parser.add_argument('--split-manifest-sha256', type=str)
    parser.add_argument('--cuda-memory-fraction', type=float, default=0.75)

    parser.add_argument(
        '--model-size',
        choices=[
            'tiny', 'edge_5mb', 'small', 'base', 'deep_s', 'deep_b',
            'deep_l', 'mobilenet_v3_small_baseline',
            'mobilenet_v3_small_mfer', 'mobilenet_v3_large_baseline',
            'mobilenet_v3_large_mfer',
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
    parser.add_argument('--dropout', type=float, default=0.4)
    parser.add_argument('--drop-path-rate', type=float, default=0.2)
    parser.add_argument('--no-ds-attention', action='store_true')
    parser.add_argument(
        '--attention-type',
        choices=['none', 'dsa', 'coordinate', 'eca', 'hybrid', 'simam'],
        default=None,
        help='MobileNetV3-Large attention; defaults to legacy DSA behavior',
    )
    parser.add_argument('--dynamic-scale-fusion', action='store_true')
    parser.add_argument(
        '--mrffi-mode', choices=['none', 'local', 'wavelet'], default='none',
    )
    parser.add_argument(
        '--mrffi-stages', choices=['last', 'all'], default='last',
    )
    parser.add_argument('--use-eac', action='store_true')
    parser.add_argument('--eac-weight', type=float, default=5.0)
    parser.add_argument('--use-rdrop', action='store_true')
    parser.add_argument('--rdrop-weight', type=float, default=1.0)
    parser.add_argument(
        '--mask-mode', choices=['none', 'semantic', 'semantic_v3', 'semantic_v4'],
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
    parser.add_argument('--boundary-loss-weight', type=float, default=0.0)
    parser.add_argument('--boundary-margin-fear', type=float, default=0.20)
    parser.add_argument('--boundary-margin-disgust', type=float, default=0.15)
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

    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--max-lr', type=float, default=0.0003)
    parser.add_argument('--weight-decay', type=float, default=0.05)
    parser.add_argument('--warmup-epochs', type=int, default=10)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument(
        '--patience',
        '--early-stopping-patience',
        dest='patience',
        type=int,
        default=100,
    )

    parser.add_argument(
        '--optimizer',
        choices=['adamw', 'adam', 'sgd', 'radam'],
        default='adamw',
    )
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--nesterov', action='store_true')
    parser.add_argument('--use-lookahead', action='store_true')
    parser.add_argument('--lookahead-k', type=int, default=5)
    parser.add_argument('--lookahead-alpha', type=float, default=0.5)

    parser.add_argument(
        '--lr-scheduler',
        choices=[
            'cosine', 'cosine_warm_restarts', 'one_cycle',
            'reduce_on_plateau', 'polynomial', 'step',
        ],
        default='cosine',
    )
    parser.add_argument('--T_0', type=int, default=30)
    parser.add_argument('--T_mult', type=int, default=2)
    parser.add_argument('--plateau-factor', type=float, default=0.5)
    parser.add_argument('--plateau-patience', type=int, default=20)
    parser.add_argument('--poly-power', type=float, default=0.9)
    parser.add_argument('--step-size', type=int, default=100)
    parser.add_argument('--step-gamma', type=float, default=0.1)

    parser.add_argument('--use-dsf-loss', action='store_true')
    parser.add_argument('--dsf-tau', type=float, default=2.0)
    parser.add_argument('--dsf-weight', type=float, default=1.5)
    parser.add_argument('--use-focal-loss', action='store_true')
    parser.add_argument('--focal-gamma', type=float, default=2.0)
    parser.add_argument(
        '--classification-loss',
        choices=['cross_entropy', 'focal', 'balanced_softmax',
                 'logit_adjustment', 'ldam'],
        default=None,
    )
    parser.add_argument('--logit-adjustment-tau', type=float, default=1.0)
    parser.add_argument('--ldam-max-margin', type=float, default=0.5)
    parser.add_argument('--ldam-scale', type=float, default=30.0)
    parser.add_argument('--label-smoothing', type=float, default=0.1)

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
    parser.add_argument('--allow-combined-imbalance', action='store_true')
    parser.add_argument('--adaptive-augment', action='store_true')
    parser.add_argument('--use-mixup', action='store_true')
    parser.add_argument('--mixup-alpha', type=float, default=0.2)
    parser.add_argument('--mixup-prob', type=float, default=0.5)
    parser.add_argument('--use-cutmix', action='store_true')
    parser.add_argument('--cutmix-alpha', type=float, default=1.0)
    parser.add_argument('--cutmix-prob', type=float, default=0.0)
    parser.add_argument('--progressive-mixcut', action='store_true')
    parser.add_argument(
        '--use-randaugment',
        '--use-randaug',
        dest='use_randaugment',
        action='store_true',
    )
    parser.add_argument('--randaugment-n', type=int, default=2)
    parser.add_argument('--randaugment-m', type=int, default=9)
    parser.add_argument('--random-erasing-prob', type=float, default=0.0)

    parser.add_argument('--health-check-interval', type=int, default=100)
    parser.add_argument('--health-window', type=int, default=20)
    parser.add_argument('--health-plateau-window', type=int, default=50)
    parser.add_argument('--health-min-mca', type=float, default=20.0)
    parser.add_argument('--health-min-macro-f1', type=float, default=15.0)
    parser.add_argument('--health-overfit-gap', type=float, default=18.0)
    parser.add_argument('--health-min-improvement', type=float, default=0.3)
    parser.add_argument('--health-max-parameter-abs', type=float, default=1e4)

    parser.add_argument('--use-amp', action='store_true', default=True)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--use-ema', action='store_true', default=True)
    parser.add_argument('--no-ema', action='store_true')
    parser.add_argument('--ema-decay', type=float, default=0.999)
    parser.add_argument('--save-state-dict-only', action='store_true', default=True)
    parser.add_argument('--no-save-state-dict', action='store_true')
    parser.add_argument('--evaluate-test', action='store_true')
    parser.add_argument(
        '--selection-metric',
        choices=['accuracy', 'mean_class_acc', 'macro_f1'],
        default='mean_class_acc',
    )
    parser.add_argument('--selection-accuracy-floor', type=float, default=0.0)
    parser.add_argument('--save-dir', type=str, default='./experiments')
    parser.add_argument('--exp-name', type=str, default='mfer_deep_b_scratch')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--init-from', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deterministic', action='store_true')

    args = parser.parse_args()
    if not 0.0 < args.val_ratio < 1.0:
        parser.error('--val-ratio must be between 0 and 1')
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error('--warmup-epochs must be in [0, epochs)')
    if args.max_lr < args.lr:
        parser.error('--max-lr must be greater than or equal to --lr')
    if args.freeze_backbone_epochs < 0:
        parser.error('--freeze-backbone-epochs must be non-negative')
    if not 0.0 < args.backbone_lr_multiplier <= 1.0:
        parser.error('--backbone-lr-multiplier must be in (0, 1]')
    if args.max_model_parameters < 1:
        parser.error('--max-model-parameters must be positive')
    if not 0.0 <= args.balance_mix_ratio <= 1.0:
        parser.error('--balance-mix-ratio must be in [0, 1]')
    if args.class_aware_fear_quota < 0 or args.class_aware_disgust_quota < 0:
        parser.error('class-aware quotas must be non-negative')
    if (args.balance_method == 'class_aware_batch'
            and args.class_aware_fear_quota + args.class_aware_disgust_quota > args.batch_size):
        parser.error('class-aware quotas exceed batch size')
    if args.eac_weight < 0:
        parser.error('--eac-weight must be non-negative')
    if args.rdrop_weight < 0:
        parser.error('--rdrop-weight must be non-negative')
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
    if args.mask_mode in SEMANTIC_MASK_MODES and not args.mask_cache_dir:
        parser.error('--mask-cache-dir is required for semantic masking')
    if args.mask_gate_mode == 'off' and args.mask_mode == 'none':
        parser.error('--mask-gate-mode off requires a semantic mask mode')
    if not args.use_msc and (
        args.use_eac or getattr(args, 'rac_weight', 0.0) > 0.0
        or getattr(args, 'expert_mode', 'none') != 'none'
        or getattr(args, 'hierarchy_mode', 'none') != 'none'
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
        args.boundary_loss_weight, args.boundary_margin_fear,
        args.boundary_margin_disgust,
    )):
        parser.error('Mask-V4 valence weights and margin must be non-negative')
    if args.mask_mode != 'semantic_v4' and args.init_from:
        parser.error('--init-from requires --mask-mode semantic_v4')
    if args.init_from and args.resume:
        parser.error('--init-from and --resume are mutually exclusive')
    if (
        (args.mrffi_mode != 'none' or args.use_eac)
        and args.model_size != 'timm_starnet_s1'
    ):
        parser.error('MRFFI-Lite and EAC currently require timm_starnet_s1')
    if args.gradient_accumulation_steps < 1:
        parser.error('--gradient-accumulation-steps must be positive')
    if args.health_check_interval < 1:
        parser.error('--health-check-interval must be positive')
    if args.health_window < 1 or args.health_plateau_window < 1:
        parser.error('health windows must be positive')
    if args.health_max_parameter_abs <= 0:
        parser.error('--health-max-parameter-abs must be positive')
    if not 0.0 <= args.selection_accuracy_floor <= 100.0:
        parser.error('--selection-accuracy-floor must be in [0, 100]')
    if not 0.0 < args.cuda_memory_fraction <= 0.80:
        parser.error('--cuda-memory-fraction must be in (0, 0.80]')
    if args.classification_loss is None:
        args.classification_loss = (
            'focal' if args.use_focal_loss else 'cross_entropy'
        )
    elif args.use_focal_loss and args.classification_loss != 'focal':
        parser.error(
            '--use-focal-loss conflicts with the selected '
            '--classification-loss'
        )
    args.use_focal_loss = args.classification_loss == 'focal'
    if args.logit_adjustment_tau < 0:
        parser.error('--logit-adjustment-tau must be non-negative')
    if args.ldam_max_margin <= 0 or args.ldam_scale <= 0:
        parser.error('LDAM margin and scale must be positive')
    if (
        args.use_focal_loss
        and args.balance_method != 'none'
        and not args.allow_combined_imbalance
    ):
        parser.error(
            'Focal loss and balanced sampling are separate ablations. '
            'Use --allow-combined-imbalance to combine them explicitly.'
        )

    args.use_amp = args.use_amp and not args.no_amp
    args.use_ema = args.use_ema and not args.no_ema
    args.save_state_dict_only = (
        args.save_state_dict_only and not args.no_save_state_dict
    )
    args.use_ds_attention = not args.no_ds_attention
    if args.attention_type is None:
        args.attention_type = 'dsa' if args.use_ds_attention else 'none'
    elif args.no_ds_attention and args.attention_type == 'dsa':
        parser.error('--no-ds-attention conflicts with --attention-type dsa')
    args.mixup_prob = max(
        0.0, min(1.0, args.mixup_prob if args.use_mixup else 0.0)
    )
    args.cutmix_prob = max(
        0.0, min(1.0, args.cutmix_prob if args.use_cutmix else 0.0)
    )
    if args.progressive_mixcut and not (args.use_mixup or args.use_cutmix):
        parser.error('--progressive-mixcut requires MixUp or CutMix')
    probability_sum = args.mixup_prob + args.cutmix_prob
    if probability_sum > 1.0:
        args.mixup_prob /= probability_sum
        args.cutmix_prob /= probability_sum
    is_external_backbone = (
        args.model_size.startswith('mobilenet_v3_')
        or args.model_size.startswith('timm_')
    )
    if args.model_size.startswith('timm_'):
        args.use_ds_attention = False
        args.attention_type = 'none'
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
    args.effective_batch_size = (
        args.batch_size * args.gradient_accumulation_steps
    )
    return args
def create_model_from_config(config):
    """Rebuild any project model from an argparse namespace or run config."""
    values = vars(config) if not isinstance(config, dict) else config
    model_size = values.get('model_size', 'deep_b')
    kwargs = {
        'dropout': float(values.get('dropout', 0.4)),
        'drop_path_rate': float(values.get('drop_path_rate', 0.2)),
        'use_ds_attention': bool(values.get('use_ds_attention', True)),
        'use_msc': bool(values.get('use_msc', True)),
    }
    if (
        model_size.startswith('mobilenet_v3_')
        or model_size.startswith('timm_')
    ):
        kwargs.update({
            'pretrained_backbone': values.get('pretrained_backbone', 'none'),
            'max_model_parameters': int(
                values.get('max_model_parameters', 4_000_000)
            ),
        })
    if model_size.startswith('timm_'):
        kwargs.update({
            'mrffi_mode': values.get('mrffi_mode', 'none'),
            'mrffi_stages': values.get('mrffi_stages', 'last'),
            'use_eac': bool(values.get('use_eac', False)),
            'rac_enabled': float(values.get('rac_weight', 0.0)) > 0.0,
            'expert_mode': values.get('expert_mode', 'none'),
            'expert_tau_list': parse_float_list(
                values.get('expert_tau_list', (0.0, 0.5, 1.0))
            ),
            'hierarchy_mode': values.get('hierarchy_mode', 'none'),
            'mask_mode': values.get('mask_mode', 'none'),
            'mask_fusion_mode': values.get('mask_fusion_mode', 'gate'),
            'mask_gate_mode': values.get('mask_gate_mode', 'on'),
            'mask_gradient_mode': values.get(
                'mask_gradient_mode', 'joint'
            ),
            'mask_region_dims': parse_mask_region_dims(
                values.get('mask_region_dims', (48, 48, 48))
            ),
            'mask_v3_mode': values.get('mask_v3_mode', 'full'),
            'mask_v3_token_dim': int(values.get('mask_v3_token_dim', 192)),
            'mask_v3_heads': int(values.get('mask_v3_heads', 4)),
            'mask_v3_local_width': int(
                values.get('mask_v3_local_width', 176)
            ),
            'mask_v3_residual_width': int(
                values.get('mask_v3_residual_width', 224)
            ),
            'mask_v3_region_dims': parse_mask_region_dims(
                values.get('mask_v3_region_dims', (96, 128, 192))
            ),
            'mask_v3_token_dropout': float(
                values.get('mask_v3_token_dropout', 0.25)
            ),
            'valence_topk_ratio': float(
                values.get('valence_topk_ratio', 0.25)
            ),
            'valence_gate_mode': values.get('valence_gate_mode', 'mouth'),
        })
    if model_size == 'mobilenet_v3_large_mfer':
        kwargs.update({
            'attention_type': values.get('attention_type'),
            'dynamic_scale_fusion': bool(
                values.get('dynamic_scale_fusion', False)
            ),
        })
    return create_mfer_model(
        model_size=model_size,
        num_classes=int(values.get('num_classes', 7)),
        **kwargs,
    )


def configure_backbone_for_epoch(model, epoch, args, logger=None):
    if not hasattr(model, 'set_backbone_trainable'):
        return
    trainable = epoch >= args.freeze_backbone_epochs
    changed = model._backbone_frozen == trainable
    model.set_backbone_trainable(trainable)
    if changed and logger is not None:
        state = 'unfrozen' if trainable else 'frozen'
        logger.log(f"pretrained backbone {state} at epoch {epoch + 1}")


def configure_mask_for_training(model, args):
    if not hasattr(model, 'set_mask_fusion_strength'):
        return 1.0
    schedule = semantic_training_schedule(args)
    strength = (
        1.0 if getattr(args, 'mask_mode', 'none') == 'semantic_v4'
        else schedule['fusion_strength']
    )
    model.set_mask_fusion_strength(strength)
    if hasattr(model, 'set_mask_token_dropout'):
        model.set_mask_token_dropout(schedule.get('v3_token_dropout', 0.0))
    if getattr(args, 'mask_mode', 'none') == 'semantic_v4':
        valence_schedule = valence_training_schedule(args)
        model.set_valence_fusion_strength(valence_schedule['fusion_strength'])
    return strength


def configure_mask_for_evaluation(model):
    if hasattr(model, 'set_mask_fusion_strength'):
        model.set_mask_fusion_strength(1.0)
    if getattr(model, 'mask_mode', 'none') == 'semantic_v4':
        model.set_valence_fusion_strength(1.0)


def _run_training(args):
    configure_cuda_memory_limit(args)
    seed_everything(args.seed, args.deterministic)

    logger = ExperimentLogger(args.save_dir, args.exp_name)
    with (logger.save_dir / 'run_config.json').open(
            'w', encoding='utf-8') as handle:
        json.dump(vars(args), handle, indent=2)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.use_amp = bool(args.use_amp and device.type == 'cuda')
    logger.log(f"device={device}, amp={args.use_amp}")
    if device.type == 'cuda':
        memory_budget_mib = (
            args.effective_cuda_memory_fraction * args.cuda_total_mib
        )
        logger.log(
            f"cuda_total={args.cuda_total_mib:.0f}MiB; "
            f"preexisting_used={args.cuda_preexisting_used_mib:.0f}MiB; "
            f"allocator_fraction={args.effective_cuda_memory_fraction:.3f}; "
            f"allocator_budget={memory_budget_mib:.0f}MiB; total_cap=80%"
        )
    logger.log(
        f"initialization={args.initialization}; "
        f"pretrained_backbone={args.pretrained_backbone}; "
        f"external_pretraining={args.external_pretraining}"
    )
    logger.log(
        f"split=train/val from train_*, val_ratio={args.val_ratio}, "
        f"split_seed={args.split_seed}"
    )
    logger.log(
        f"micro_batch={args.batch_size}; "
        f"gradient_accumulation={args.gradient_accumulation_steps}; "
        f"effective_batch={args.effective_batch_size}; "
        f"health_check_interval={args.health_check_interval}"
    )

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
        use_randaug=False,
        random_erasing_prob=0.0,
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
    record_raf_partition(args, train_dataset, val_dataset, logger.save_dir)
    logger.log(
        f"train_samples={len(train_dataset)}, val_samples={len(val_dataset)}"
    )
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

    model = create_model_from_config(args).to(device)
    parent_provenance = None
    if args.init_from:
        parent_provenance = warm_start_semantic_v4(
            model, args.init_from, device
        )
        args.parent_checkpoint_provenance = parent_provenance
    elif args.resume:
        resume_metadata = load_checkpoint(args.resume, torch.device('cpu'))
        saved_args = resume_metadata.get('args', {})
        if saved_args.get('parent_checkpoint_provenance') is not None:
            args.parent_checkpoint_provenance = saved_args[
                'parent_checkpoint_provenance'
            ]
    configure_backbone_for_epoch(model, 0, args, logger)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    args.total_parameters = total_parameters
    args.model_channels = list(model.channels)
    args.model_depths = list(model.depths)
    args.model_expansion_ratio = model.expansion_ratio
    args.input_size = int(getattr(model, 'input_size', 224))
    args.feature_reductions = list(
        getattr(model, 'feature_reductions', [])
    )
    if hasattr(model, 'timm_model_name'):
        args.timm_model_name = model.timm_model_name
        args.timm_version = model.timm_version
        args.pretrained_weights_name = model.pretrained_weights_name
        args.mrffi_mode = model.mrffi_mode
        args.mrffi_stages = model.mrffi_stages
        args.wavelet_type = model.wavelet_type
        args.mrffi_stage_config = model.mrffi_stage_config
        args.mrffi_parameters = sum(
            parameter.numel()
            for parameter in model.mrffi_adapters.parameters()
        )
        args.mask_mode = model.mask_mode
        args.mask_fusion_mode = model.mask_fusion_mode
        args.mask_gate_mode = model.mask_gate_mode
        args.mask_gradient_mode = model.mask_gradient_mode
        args.mask_region_dims = list(model.mask_region_dims)
        args.mask_parameters = (
            sum(
                parameter.numel()
                for parameter in model.semantic_mask_adapter.parameters()
            )
            if model.semantic_mask_adapter is not None else 0
        )
        args.semantic_mask_config = model.semantic_mask_config
        args.mask_v3_mode = getattr(model, 'mask_v3_mode', 'full')
        args.mask_v3_token_dim = getattr(model, 'mask_v3_token_dim', 192)
        args.mask_v3_heads = getattr(model, 'mask_v3_heads', 4)
        args.mask_v3_local_width = getattr(model, 'mask_v3_local_width', 176)
        args.mask_v3_residual_width = getattr(
            model, 'mask_v3_residual_width', 224
        )
        args.mask_v3_region_dims = list(getattr(
            model, 'mask_v3_region_dims', (96, 128, 192)
        ))
        args.mask_v3_parameters = (
            sum(
                parameter.numel()
                for parameter in model.semantic_mask_adapter.parameters()
            )
            if args.mask_mode == 'semantic_v3' else 0
        )
        args.valence_topk_ratio = getattr(model, 'valence_topk_ratio', 0.25)
        args.valence_gate_mode = getattr(model, 'valence_gate_mode', 'mouth')
        args.valence_parameters = (
            sum(
                parameter.numel()
                for name, parameter in model.semantic_mask_adapter.named_parameters()
                if name.startswith('valence_')
            )
            if args.mask_mode == 'semantic_v4' else 0
        )
    if hasattr(model, 'backbone_parameters'):
        args.backbone_parameters = sum(
            parameter.numel() for parameter in model.backbone_parameters()
        )
        args.head_parameters = total_parameters - args.backbone_parameters
        args.msc_parameters = (
            sum(parameter.numel() for parameter in model.classifier.parameters())
            if model.use_msc else 0
        )
    with (logger.save_dir / 'run_config.json').open(
            'w', encoding='utf-8') as handle:
        json.dump(vars(args), handle, indent=2)
    logger.log(
        f"architecture={args.model_size}; channels={model.channels}; "
        f"depths={model.depths}; expansion={model.expansion_ratio}; "
        f"parameters={total_parameters}"
    )

    if args.classification_loss == 'focal':
        criterion = FocalLoss(
            gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
        )
    elif args.classification_loss in {
            'balanced_softmax', 'logit_adjustment'}:
        tau = (
            1.0 if args.classification_loss == 'balanced_softmax'
            else args.logit_adjustment_tau
        )
        criterion = LogitAdjustedCrossEntropy(
            train_dataset.class_counts,
            tau=tau,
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
        criterion = nn.CrossEntropyLoss(
            label_smoothing=args.label_smoothing
        )

    dsf_criterion = None
    if args.use_dsf_loss:
        dsf_criterion = DSFLossOptimized(
            num_classes=args.num_classes,
            feature_dim=model.feature_dim,
            tau=args.dsf_tau,
        ).to(device)

    optimizer = build_optimizer(model, args, logger)
    scheduler = build_scheduler(optimizer, train_loader, args)
    scaler = create_grad_scaler(args.use_amp)
    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None

    # Optional heads consume different numbers of random values while they are
    # initialized. Reset runtime randomness so seeded ablations use identical
    # augmentation, Dropout, and DropPath streams. Resume restores its saved
    # RNG state below after this reset.
    seed_everything(args.seed, args.deterministic)

    start_epoch = 0
    best_score = -float('inf')
    best_acc = 0.0
    best_mean_acc = 0.0
    best_checkpoint_path = logger.save_dir / 'best_model.pth'
    last_checkpoint_path = logger.save_dir / 'last_model.pth'
    objective_paths = {
        'accuracy': logger.save_dir / 'best_accuracy_model.pth',
        'mean_class_acc': logger.save_dir / 'best_mca_model.pth',
        'macro_f1': logger.save_dir / 'best_macro_f1_model.pth',
    }
    objective_best_scores = {
        metric: -float('inf') for metric in objective_paths
    }
    patience_counter = 0
    stopped_for_health = False

    if args.resume:
        logger.log(f"resuming from {args.resume}")
        checkpoint = load_checkpoint(args.resume, device)
        checkpoint_metric = checkpoint.get('selection_metric')
        if (
            checkpoint_metric is not None
            and checkpoint_metric != args.selection_metric
        ):
            raise RuntimeError("cannot change --selection-metric when resuming")
        raw_state = checkpoint.get(
            'raw_model_state_dict',
            checkpoint.get('model_state_dict', checkpoint),
        )
        try:
            model.load_state_dict(raw_state)
        except RuntimeError as exc:
            raise RuntimeError(
                "checkpoint architecture is incompatible with the corrected "
                "multi-scale/attention model; start a new run"
            ) from exc

        if ema is not None:
            ema_state = checkpoint.get(
                'ema_state_dict',
                checkpoint.get('model_state_dict'),
            )
            if ema_state is not None:
                ema.ema.load_state_dict(ema_state)
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if scaler is not None and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        if dsf_criterion is not None and 'dsf_state_dict' in checkpoint:
            dsf_criterion.load_state_dict(checkpoint['dsf_state_dict'])

        rng_state = checkpoint.get('rng_state', {})
        if 'python' in rng_state:
            random.setstate(rng_state['python'])
        if 'numpy' in rng_state:
            np.random.set_state(rng_state['numpy'])
        if 'torch' in rng_state:
            torch.set_rng_state(rng_state['torch'].cpu())
        if device.type == 'cuda' and 'cuda' in rng_state:
            torch.cuda.set_rng_state_all([
                state.cpu() for state in rng_state['cuda']
            ])
        if (
            rng_state.get('train_loader_generator') is not None
            and train_loader.generator is not None
        ):
            train_loader.generator.set_state(
                rng_state['train_loader_generator'].cpu()
            )

        start_epoch = checkpoint.get('epoch', -1) + 1
        best_score = checkpoint.get(
            'best_score',
            checkpoint.get('best_mean_acc', -float('inf')),
        )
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

    for epoch in range(start_epoch, args.epochs):
        args.training_epoch_index = epoch
        configure_backbone_for_epoch(model, epoch, args, logger)
        configure_mask_for_training(model, args)
        start_time = time.time()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        set_warmup_lr(optimizer, epoch, args)
        epoch_learning_rate = optimizer.param_groups[0]['lr']

        train_metrics = train_epoch(
            model,
            train_loader,
            criterion,
            dsf_criterion,
            optimizer,
            device,
            scaler,
            args,
            scheduler=scheduler,
            ema=ema,
        )
        eval_model = ema.ema if ema is not None else model
        configure_mask_for_evaluation(eval_model)
        val_metrics = evaluate(
            eval_model,
            val_loader,
            criterion,
            device,
            args.num_classes,
        )
        step_epoch_scheduler(scheduler, epoch, val_metrics, args)
        logger.update(train_metrics, val_metrics)
        logger.save_history()

        elapsed_seconds = time.time() - start_time
        memory_log = ""
        memory_stats = {}
        if device.type == 'cuda':
            peak_mib = torch.cuda.max_memory_allocated(device) / 1024 / 1024
            allocated_mib = torch.cuda.memory_allocated(device) / 1024 / 1024
            reserved_mib = torch.cuda.memory_reserved(device) / 1024 / 1024
            memory_stats = {
                'peak_mib': peak_mib,
                'allocated_mib': allocated_mib,
                'reserved_mib': reserved_mib,
            }
            memory_log = (
                f" cuda_peak={peak_mib:.0f}MiB "
                f"cuda_reserved={reserved_mib:.0f}MiB"
            )

        score = checkpoint_selection_score(
            val_metrics, args.selection_metric, args.selection_accuracy_floor
        )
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

        health_record = evaluate_training_health(
            model,
            logger,
            epoch + 1,
            args,
            train_metrics,
        )
        if health_record is not None:
            logger.log(
                f"health_check epoch={epoch + 1} "
                f"action={health_record['action']} "
                f"param_l2={health_record['parameter_l2_norm']:.4f} "
                f"param_max={health_record['parameter_max_abs']:.4f} "
                f"nonfinite={health_record['nonfinite_parameter_count']} "
                f"train_val_gap={health_record['recent_train_val_gap']:.2f} "
                f"reasons={health_record['reasons']}"
            )

        scaler_scale = scaler.get_scale() if scaler is not None else 1.0
        logger.save_epoch_record(
            epoch=epoch + 1,
            elapsed_seconds=elapsed_seconds,
            learning_rate=epoch_learning_rate,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            memory_stats=memory_stats,
            best_score=best_score,
            is_best=is_best,
            patience_counter=patience_counter,
            scaler_scale=scaler_scale,
        )
        logger.log(
            f"epoch={epoch + 1}/{args.epochs} "
            f"time={elapsed_seconds:.1f}s "
            f"lr={epoch_learning_rate:.6g} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.2f} "
            f"grad_norm={train_metrics['mean_gradient_norm']:.3f} "
            f"val_acc={val_metrics['accuracy']:.2f} "
            f"val_mca={val_metrics['mean_class_acc']:.2f} "
            f"val_macro_f1={val_metrics['macro_f1']:.2f}"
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
            + memory_log
        )

        selected_model = ema.ema if ema is not None else model
        payload = {
            'format_version': 3,
            'epoch': epoch,
            'selection_metric': args.selection_metric,
            'best_score': float(best_score),
            'best_acc': float(best_acc),
            'best_mean_acc': float(best_mean_acc),
            'objective_best_scores': objective_best_scores,
            'patience_counter': patience_counter,
            # This state exactly matches the model used for validation.
            'model_state_dict': selected_model.state_dict(),
            'raw_model_state_dict': model.state_dict(),
            'ema_state_dict': ema.ema.state_dict() if ema is not None else None,
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'class_acc': torch.as_tensor(val_metrics['class_acc']),
            'confusion_matrix': torch.as_tensor(
                val_metrics['confusion_matrix']
            ),
            'args': vars(args),
            'training_history': logger.history,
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
        if dsf_criterion is not None:
            payload['dsf_state_dict'] = dsf_criterion.state_dict()

        if is_best:
            save_checkpoint_atomic(payload, best_checkpoint_path)

            if args.mask_mode in SEMANTIC_MASK_MODES:
                save_semantic_mask_audit(
                    selected_model,
                    val_loader,
                    device,
                    logger.save_dir / 'mask_audit',
                    epoch + 1,
                )

            if args.save_state_dict_only:
                state_path = logger.save_dir / 'best_state_dict.pth'
                file_size = save_state_dict_only(
                    selected_model,
                    state_path,
                    enforce_edge_budget=args.model_size == 'edge_5mb',
                )
                logger.log(
                    f"saved selected state_dict: "
                    f"{file_size / 1024 / 1024:.2f}MB"
                )

            with (logger.save_dir / 'best_metrics.json').open(
                    'w', encoding='utf-8') as handle:
                json.dump(
                    {
                        'epoch': epoch + 1,
                        'selection_metric': args.selection_metric,
                        'best_score': float(best_score),
                        'validation': metrics_to_json(val_metrics),
                        'args': vars(args),
                    },
                    handle,
                    indent=2,
                )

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

        # last_model.pth is the recovery point; best_model.pth is selection only.
        # Save it after best_model so a crash cannot hide a newly selected best.
        save_checkpoint_atomic(payload, last_checkpoint_path)
        write_training_status(args, 'running', completed_epochs=epoch + 1,
                              last_checkpoint_sha256=file_sha256(last_checkpoint_path))

        if health_record is not None and health_record['action'] == 'stop':
            stopped_for_health = True
            with (logger.save_dir / 'health_stop.json').open(
                    'w', encoding='utf-8') as handle:
                json.dump(health_record, handle, indent=2)
            logger.log(
                f"health stop at epoch {epoch + 1}: "
                f"{', '.join(health_record['reasons'])}"
            )
            break

        if patience_counter >= args.patience:
            logger.log(f"early stopping after {args.patience} stale epochs")
            break

    completion_label = 'health-stopped' if stopped_for_health else 'complete'
    completed_epochs = len(logger.history['val_acc'])
    status = ('health_stopped' if stopped_for_health else
              'early_stopped' if patience_counter >= args.patience and completed_epochs < args.epochs
              else 'completed')
    write_training_status(args, status, completed_epochs=completed_epochs,
                          best_checkpoint=str(best_checkpoint_path),
                          best_checkpoint_sha256=(file_sha256(best_checkpoint_path)
                                                  if best_checkpoint_path.is_file() else None))
    if stopped_for_health:
        raise RuntimeError('training stopped by health checks; inspect health_stop.json')
    logger.log(
        f"training {completion_label}: best_acc={best_acc:.2f}, "
        f"best_mca={best_mean_acc:.2f}, "
        f"best_{args.selection_metric}={best_score:.2f}"
    )

    if not args.evaluate_test:
        logger.log(
            "official RAF-DB test was not evaluated; use --evaluate-test "
            "only for the final selected configuration"
        )
        return

    checkpoint_path = best_checkpoint_path
    if not checkpoint_path.is_file() and args.resume:
        checkpoint_path = Path(args.resume)
    if not checkpoint_path.is_file():
        raise RuntimeError("no selected checkpoint is available for final test")

    checkpoint = load_checkpoint(checkpoint_path, device)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loader, test_dataset = get_balanced_dataloader(
        args.data_dir,
        phase='test',
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        balance_method='none',
        use_randaug=False,
        random_erasing_prob=0.0,
        adaptive_augment=False,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
    )
    test_metrics = evaluate(
        model,
        test_loader,
        criterion,
        device,
        args.num_classes,
    )
    test_payload = {
        'checkpoint': str(checkpoint_path),
        'samples': len(test_dataset),
        'official_test': metrics_to_json(test_metrics),
    }
    with (logger.save_dir / 'official_test_metrics.json').open(
            'w', encoding='utf-8') as handle:
        json.dump(test_payload, handle, indent=2)
    logger.log(
        f"official test: acc={test_metrics['accuracy']:.2f}, "
        f"mca={test_metrics['mean_class_acc']:.2f}, "
        f"macro_f1={test_metrics['macro_f1']:.2f}"
    )


def main():
    run_with_training_status(parse_args(), _run_training)


if __name__ == '__main__':
    main()
