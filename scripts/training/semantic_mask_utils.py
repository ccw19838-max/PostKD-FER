"""Shared semantic-mask targets, losses, perturbations, and metrics."""

import math

import torch
import torch.nn.functional as F


MASK_CLASSES = 4
MASK_IGNORE_INDEX = 255
REGION_NAMES = ('background', 'face', 'upper_face', 'mouth')
DICE_REGION_WEIGHTS = (0.0, 0.25, 0.5, 1.0)
VALENCE_POSITIVE_CLASS = 0
VALENCE_NEGATIVE_CLASS = 1
VALENCE_POSITIVE_LABELS = (3,)
VALENCE_NEGATIVE_LABELS = (1, 2, 4, 5)
VALENCE_IGNORED_LABELS = (0, 6)


def semantic_training_schedule(args):
    """Return effective semantic-mask settings for the current epoch."""
    schedule = getattr(args, 'mask_schedule', 'legacy')
    if schedule == 'legacy':
        return {
            'fusion_strength': 1.0,
            'ce_weight': args.mask_ce_weight,
            'dice_weight': args.mask_dice_weight,
            'consistency_weight': args.mask_consistency_weight,
            'flip_weight': args.mask_flip_weight,
            'ebst_probability': args.mask_ebst_prob,
            'v3_strength': 1.0,
            'v3_token_dropout': getattr(args, 'mask_v3_token_dropout', 0.25),
            'v3_token_weight': getattr(args, 'mask_v3_token_aux_weight', 0.10),
            'v3_consistency_weight': getattr(
                args, 'mask_v3_consistency_weight', 0.05
            ),
            'v3_local_weight': getattr(args, 'mask_v3_local_weight', 0.10),
            'v3_reconstruction_weight': getattr(
                args, 'mask_v3_reconstruction_weight', 0.05
            ),
            'v3_diversity_weight': getattr(
                args, 'mask_v3_diversity_weight', 0.0
            ),
        }
    if schedule != 'stable300':
        raise ValueError(f'unsupported mask schedule: {schedule}')

    epoch = int(getattr(args, 'training_epoch_index', 0)) + 1
    warmup_epochs = int(getattr(args, 'mask_warmup_epochs', 20))
    ramp_epochs = int(getattr(args, 'mask_ramp_epochs', 40))
    ramp_end = warmup_epochs + ramp_epochs
    if epoch <= warmup_epochs:
        fusion_strength = 0.0
    elif epoch <= ramp_end:
        fusion_strength = (epoch - warmup_epochs) / max(1, ramp_epochs)
    else:
        fusion_strength = 1.0

    if epoch <= ramp_end:
        supervised_scale = 1.0
    elif epoch <= 270:
        supervised_scale = 0.5
    else:
        supervised_scale = 0.2
    robust_window = 61 <= epoch <= 210
    if epoch <= warmup_epochs:
        token_dropout = 0.0
    elif epoch <= ramp_end:
        token_dropout = getattr(args, 'mask_v3_token_dropout', 0.25) * (
            (epoch - warmup_epochs) / max(1, ramp_epochs)
        )
    elif epoch <= 270:
        token_dropout = getattr(args, 'mask_v3_token_dropout', 0.25)
    else:
        token_dropout = 0.05
    v3_scale = fusion_strength
    late_scale = 0.5 if epoch <= 270 and epoch > ramp_end else (
        0.2 if epoch > 270 else 1.0
    )
    return {
        'fusion_strength': min(1.0, max(0.0, fusion_strength)),
        'ce_weight': args.mask_ce_weight * supervised_scale,
        'dice_weight': args.mask_dice_weight * supervised_scale,
        'consistency_weight': (
            args.mask_consistency_weight if robust_window else 0.0
        ),
        'flip_weight': args.mask_flip_weight * fusion_strength,
        'ebst_probability': args.mask_ebst_prob if robust_window else 0.0,
        'v3_strength': v3_scale,
        'v3_token_dropout': token_dropout,
        'v3_token_weight': getattr(args, 'mask_v3_token_aux_weight', 0.10)
        * late_scale,
        'v3_consistency_weight': getattr(
            args, 'mask_v3_consistency_weight', 0.05
        ) if robust_window else 0.0,
        'v3_local_weight': getattr(args, 'mask_v3_local_weight', 0.10)
        * late_scale,
        'v3_reconstruction_weight': getattr(
            args, 'mask_v3_reconstruction_weight', 0.05
        ) * late_scale,
        'v3_diversity_weight': getattr(
            args, 'mask_v3_diversity_weight', 0.0
        ),
    }


def valence_training_schedule(args):
    """Return Mask-V4 fusion and loss weights for the current epoch."""
    schedule = getattr(args, 'valence_schedule', 'legacy')
    if schedule == 'legacy':
        return {
            'fusion_strength': 1.0,
            'classification_weight': getattr(args, 'valence_loss_weight', 0.10),
            'consistency_weight': getattr(
                args, 'valence_consistency_weight', 0.05
            ),
            'area_weight': getattr(args, 'valence_area_weight', 0.02),
        }
    if schedule != 'stable300':
        raise ValueError(f'unsupported valence schedule: {schedule}')
    epoch = int(getattr(args, 'training_epoch_index', 0)) + 1
    if epoch <= 10:
        fusion_strength = 0.0
    elif epoch <= 40:
        fusion_strength = (epoch - 10) / 30.0
    else:
        fusion_strength = 1.0
    if epoch <= 210:
        loss_scale = 1.0
    elif epoch <= 270:
        loss_scale = 0.5
    else:
        loss_scale = 0.5
    consistency_active = 41 <= epoch <= 270
    return {
        'fusion_strength': min(1.0, max(0.0, fusion_strength)),
        'classification_weight': getattr(
            args, 'valence_loss_weight', 0.10
        ) * loss_scale,
        'consistency_weight': (
            getattr(args, 'valence_consistency_weight', 0.05) * loss_scale
            if consistency_active else 0.0
        ),
        'area_weight': getattr(args, 'valence_area_weight', 0.02) * loss_scale,
    }


def valence_targets_from_labels(labels, fear_weight=2.0,
                                disgust_weight=1.5):
    """Map seven RAF-DB classes to weighted image-level valence targets."""
    if labels.ndim != 1:
        raise ValueError('emotion labels must have shape [B]')
    targets = torch.zeros(
        labels.shape[0], 2, device=labels.device, dtype=torch.float32
    )
    targets[labels.eq(3), VALENCE_POSITIVE_CLASS] = 1.0
    negative = labels.eq(1) | labels.eq(2) | labels.eq(4) | labels.eq(5)
    targets[negative, VALENCE_NEGATIVE_CLASS] = 1.0
    sample_weights = torch.ones_like(labels, dtype=torch.float32)
    sample_weights[labels.eq(1)] = float(fear_weight)
    sample_weights[labels.eq(2)] = float(disgust_weight)
    valid = targets.sum(dim=1)
    return targets, valid, sample_weights


def mixed_valence_targets(labels, mixed=False, labels_a=None, labels_b=None,
                          lam=1.0, fear_weight=2.0,
                          disgust_weight=1.5):
    """Preserve only valid positive/negative mass after MixUp or CutMix."""
    if not mixed:
        targets, valid, weights = valence_targets_from_labels(
            labels, fear_weight=fear_weight,
            disgust_weight=disgust_weight,
        )
        return targets * weights.unsqueeze(1), valid
    if labels_a is None or labels_b is None:
        raise ValueError('mixed valence targets require both source labels')
    first, first_valid, first_weights = valence_targets_from_labels(
        labels_a, fear_weight=fear_weight, disgust_weight=disgust_weight
    )
    second, second_valid, second_weights = valence_targets_from_labels(
        labels_b, fear_weight=fear_weight, disgust_weight=disgust_weight
    )
    lam = float(lam)
    targets = (
        lam * first * first_weights.unsqueeze(1)
        + (1.0 - lam) * second * second_weights.unsqueeze(1)
    )
    valid_mass = lam * first_valid + (1.0 - lam) * second_valid
    return targets, valid_mass


def valence_classification_loss(logits, targets, valid_mass, margin=0.20):
    """Weighted soft CE plus a confidence-aware binary valence margin."""
    target_mass = targets.sum(dim=1)
    usable = valid_mass.gt(0) & target_mass.gt(0)
    if not usable.any():
        return logits.sum() * 0.0
    normalized = targets / target_mass.unsqueeze(1).clamp_min(1e-6)
    soft_ce = -(normalized * F.log_softmax(logits, dim=1)).sum(dim=1)
    soft_ce = (soft_ce * target_mass * usable).sum() / (
        target_mass[usable].sum().clamp_min(1e-6)
    )
    preference = (
        (normalized[:, 0] - normalized[:, 1])
        * (logits[:, 0] - logits[:, 1])
    )
    confidence = (normalized[:, 0] - normalized[:, 1]).abs()
    margin_loss = F.relu(float(margin) - preference) * confidence
    margin_loss = (margin_loss * target_mass * usable).sum() / (
        target_mass[usable].sum().clamp_min(1e-6)
    )
    return soft_ce + margin_loss


def minority_boundary_loss(logits, labels, margin_fear=0.20,
                           margin_disgust=0.15):
    """Separate Fear/Disgust from their observed dominant confusions."""
    losses = []
    fear = labels.eq(1)
    if bool(fear.any()):
        competitors = logits[fear][:, (0, 4)].max(dim=1).values
        losses.append(F.relu(competitors - logits[fear, 1] + margin_fear))
    disgust = labels.eq(2)
    if bool(disgust.any()):
        competitors = logits[disgust][:, (6, 4, 5)].max(dim=1).values
        losses.append(F.relu(
            competitors - logits[disgust, 2] + margin_disgust
        ))
    if not losses:
        return logits.sum() * 0.0
    return torch.cat(losses).mean()


def valence_map_consistency_loss(first_logits, second_logits, foreground):
    """Symmetric per-pixel KL after horizontally aligning the second view."""
    second_logits = torch.flip(second_logits, dims=(-1,))
    if foreground.shape[-2:] != first_logits.shape[-2:]:
        foreground = F.interpolate(
            foreground, size=first_logits.shape[-2:], mode='bilinear',
            align_corners=False,
        )
    first_log = F.log_softmax(first_logits, dim=1)
    second_log = F.log_softmax(second_logits, dim=1)
    first_probability = first_log.exp()
    second_probability = second_log.exp()
    divergence = 0.5 * (
        (first_probability * (first_log - second_log)).sum(dim=1, keepdim=True)
        + (second_probability * (second_log - first_log)).sum(
            dim=1, keepdim=True
        )
    )
    return (divergence * foreground).sum() / foreground.sum().clamp_min(1.0)


def valence_area_loss(probabilities, semantic_probabilities, targets,
                      valid_mass, target_ratio=0.25):
    """Keep target-valence evidence localized without prescribing pixels."""
    if semantic_probabilities.shape[-2:] != probabilities.shape[-2:]:
        semantic_probabilities = F.interpolate(
            semantic_probabilities,
            size=probabilities.shape[-2:],
            mode='bilinear',
            align_corners=False,
        )
    foreground = semantic_probabilities[:, 1:].sum(
        dim=1, keepdim=True
    ).clamp(0.0, 1.0)
    normalized_probability = probabilities / foreground.clamp_min(1e-6)
    target_mass = targets.sum(dim=1, keepdim=True)
    target_distribution = targets / target_mass.clamp_min(1e-6)
    response = (
        normalized_probability * target_distribution.unsqueeze(-1).unsqueeze(-1)
    ).sum(dim=1, keepdim=True)
    confident_response = F.relu(response - 0.5) * 2.0
    observed_area = (confident_response * foreground).sum(dim=(-2, -1)) / (
        foreground.sum(dim=(-2, -1)).clamp_min(1.0)
    )
    lower = float(target_ratio) * 0.5
    upper = min(1.0, float(target_ratio) * 2.0)
    penalty = F.relu(lower - observed_area) + F.relu(observed_area - upper)
    usable = valid_mass.gt(0).to(dtype=penalty.dtype).view(-1, 1)
    return (penalty * usable).sum() / usable.sum().clamp_min(1.0)


def unpack_batch(batch):
    """Return images, labels, and an optional semantic mask tensor."""
    if len(batch) == 2:
        images, labels = batch
        return images, labels, None
    if len(batch) == 3:
        images, labels, semantic_masks = batch
        return images, labels, semantic_masks
    raise ValueError(f'expected a 2- or 3-field batch, got {len(batch)}')


def semantic_targets_from_labels(labels, num_classes=MASK_CLASSES,
                                 ignore_index=MASK_IGNORE_INDEX):
    if labels.ndim != 3:
        raise ValueError('semantic mask labels must have shape [B,H,W]')
    valid = labels.ne(ignore_index)
    safe_labels = labels.masked_fill(~valid, 0)
    if valid.any() and int(safe_labels[valid].max()) >= num_classes:
        raise ValueError('semantic mask contains a class outside [0, 3]')
    targets = F.one_hot(
        safe_labels.long(), num_classes=num_classes
    ).permute(0, 3, 1, 2).to(dtype=torch.float32)
    return targets * valid.unsqueeze(1)


def resize_semantic_targets(targets, size):
    if targets.shape[-2:] == tuple(size):
        return targets
    return F.interpolate(targets, size=size, mode='area')


def mixup_semantic_targets(targets, index, lam):
    return lam * targets + (1.0 - lam) * targets[index]


def cutmix_semantic_targets(targets, index, box):
    x1, y1, x2, y2 = box
    mixed = targets.clone()
    mixed[:, :, y1:y2, x1:x2] = targets[index, :, y1:y2, x1:x2]
    return mixed


def semantic_mask_losses(logits, targets):
    """Soft CE plus foreground-weighted Dice with zero-mass ignore pixels."""
    targets = resize_semantic_targets(targets, logits.shape[-2:])
    valid_mass = targets.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
    target_mass = valid_mass.sum().clamp_min(1.0)
    soft_ce = -(
        targets * F.log_softmax(logits, dim=1)
    ).sum() / target_mass

    probabilities = logits.softmax(dim=1)
    dice_values = []
    weighted_dice_loss = logits.new_zeros(())
    weight_sum = 0.0
    for class_index, weight in enumerate(DICE_REGION_WEIGHTS):
        prediction = probabilities[:, class_index:class_index + 1] * valid_mass
        target = targets[:, class_index:class_index + 1]
        intersection = (prediction * target).sum()
        denominator = prediction.sum() + target.sum()
        dice = (2.0 * intersection + 1.0) / (denominator + 1.0)
        dice_values.append(dice)
        if weight > 0:
            weighted_dice_loss = weighted_dice_loss + weight * (1.0 - dice)
            weight_sum += weight
    weighted_dice_loss = weighted_dice_loss / weight_sum
    return {
        'soft_ce': soft_ce,
        'dice_loss': weighted_dice_loss,
        'dice': torch.stack(dice_values),
    }


def symmetric_logits_kl(first_logits, second_logits):
    first_log = F.log_softmax(first_logits, dim=1)
    second_log = F.log_softmax(second_logits, dim=1)
    first_prob = first_log.exp()
    second_prob = second_log.exp()
    return 0.5 * (
        (first_prob * (first_log - second_log)).sum(dim=1).mean()
        + (second_prob * (second_log - first_log)).sum(dim=1).mean()
    )


def _normalize_perturbed_foreground(foreground):
    foreground = foreground.clamp_min(0.0)
    total = foreground.sum(dim=1, keepdim=True)
    foreground = foreground / total.clamp_min(1.0)
    background = (1.0 - foreground.sum(dim=1, keepdim=True)).clamp_min(0.0)
    return torch.cat([background, foreground], dim=1)


def perturb_semantic_probabilities(probabilities, apply_probability=0.5):
    """Apply differentiable EBST shifts, morphology, or occlusion."""
    if not 0.0 <= apply_probability <= 1.0:
        raise ValueError('EBST probability must be in [0, 1]')
    batch, _channels, height, width = probabilities.shape
    outputs = []
    for index in range(batch):
        sample = probabilities[index:index + 1]
        if float(torch.rand((), device=probabilities.device)) >= apply_probability:
            outputs.append(sample)
            continue
        foreground = sample[:, 1:]
        operation = int(torch.randint(3, (1,), device=probabilities.device))
        if operation == 0:
            shift_y = int(torch.randint(-2, 3, (1,), device=probabilities.device))
            shift_x = int(torch.randint(-2, 3, (1,), device=probabilities.device))
            shifted = torch.roll(foreground, (shift_y, shift_x), dims=(-2, -1))
            keep = torch.ones(
                (1, 1, height, width),
                device=probabilities.device,
                dtype=probabilities.dtype,
            )
            if shift_y > 0:
                keep = keep * (torch.arange(
                    height, device=probabilities.device
                ).view(1, 1, height, 1) >= shift_y)
            elif shift_y < 0:
                keep = keep * (torch.arange(
                    height, device=probabilities.device
                ).view(1, 1, height, 1) < height + shift_y)
            if shift_x > 0:
                keep = keep * (torch.arange(
                    width, device=probabilities.device
                ).view(1, 1, 1, width) >= shift_x)
            elif shift_x < 0:
                keep = keep * (torch.arange(
                    width, device=probabilities.device
                ).view(1, 1, 1, width) < width + shift_x)
            foreground = shifted * keep
        elif operation == 1:
            dilate = bool(torch.randint(2, (1,), device=probabilities.device))
            foreground = (
                F.max_pool2d(foreground, 3, stride=1, padding=1)
                if dilate else
                1.0 - F.max_pool2d(
                    1.0 - foreground, 3, stride=1, padding=1
                )
            )
        else:
            max_area = max(1, int(0.15 * height * width))
            box_height = int(torch.randint(
                1, max(2, int(math.sqrt(max_area)) + 1), (1,),
                device=probabilities.device,
            ))
            box_width = max(1, min(width, max_area // box_height))
            box_width = int(torch.randint(
                1, box_width + 1, (1,), device=probabilities.device
            ))
            top = int(torch.randint(
                0, height - box_height + 1, (1,), device=probabilities.device
            ))
            left = int(torch.randint(
                0, width - box_width + 1, (1,), device=probabilities.device
            ))
            keep = torch.ones(
                (1, 1, height, width),
                device=probabilities.device,
                dtype=probabilities.dtype,
            )
            rows = torch.arange(
                height, device=probabilities.device
            ).view(1, 1, height, 1)
            columns = torch.arange(
                width, device=probabilities.device
            ).view(1, 1, 1, width)
            occluded = (
                (rows >= top) & (rows < top + box_height)
                & (columns >= left) & (columns < left + box_width)
            )
            foreground = foreground * keep.masked_fill(occluded, 0.0)
        outputs.append(_normalize_perturbed_foreground(foreground))
    return torch.cat(outputs, dim=0)


def _mixed_token_loss(logits, mixed, labels, labels_a, labels_b, lam):
    if not mixed:
        return F.cross_entropy(logits, labels)
    return (
        float(lam) * F.cross_entropy(logits, labels_a)
        + (1.0 - float(lam)) * F.cross_entropy(logits, labels_b)
    )


def attention_diversity_loss(attention_maps):
    if attention_maps is None or attention_maps.shape[1] < 2:
        return attention_maps.new_zeros(()) if attention_maps is not None else 0.0
    flattened = F.normalize(attention_maps.flatten(2), dim=-1)
    similarity = torch.matmul(flattened, flattened.transpose(1, 2))
    count = attention_maps.shape[1]
    off_diagonal = similarity - torch.eye(
        count, device=attention_maps.device, dtype=attention_maps.dtype
    ).unsqueeze(0)
    return off_diagonal.square().sum() / max(1, attention_maps.shape[0] * count * (count - 1))


def reconstruction_loss(reconstruction):
    if not reconstruction:
        return None
    predictions = reconstruction.get('predictions', [])
    targets = reconstruction.get('targets', [])
    masks = reconstruction.get('masks', [])
    losses = []
    for prediction, target, mask in zip(predictions, targets, masks):
        error = F.smooth_l1_loss(prediction, target, reduction='none')
        weighted = error * mask
        denominator = mask.sum().clamp_min(1.0) * prediction.shape[1]
        losses.append(weighted.sum() / denominator)
    if not losses:
        return None
    return sum(losses) / len(losses)


def semantic_objective(model, model_output, targets, args,
                       flipped_output=None, mixed=False, labels=None,
                       labels_a=None, labels_b=None, lam=1.0):
    if targets is None:
        raise RuntimeError('semantic mask mode requires pseudo-mask targets')
    logits = model_output.get('semantic_mask_logits')
    probabilities = model_output.get('semantic_mask_probabilities')
    source_features = model_output.get('semantic_source_feature_maps')
    if logits is None or probabilities is None or source_features is None:
        raise RuntimeError('model did not return semantic mask training outputs')
    schedule = semantic_training_schedule(args)
    supervised = semantic_mask_losses(logits, targets)
    consistency = logits.new_zeros(())
    perturbed_output = None
    if (
        schedule['consistency_weight'] > 0.0
        and schedule['ebst_probability'] > 0.0
    ):
        perturbed = perturb_semantic_probabilities(
            probabilities, schedule['ebst_probability']
        )
        perturbed_output = model.classify_with_semantic_probabilities(
            source_features, perturbed
        )
        consistency = symmetric_logits_kl(
            model_output['logits'], perturbed_output['logits']
        )
    flip_loss = logits.new_zeros(())
    if flipped_output is not None:
        flipped_probabilities = flipped_output.get(
            'semantic_mask_probabilities'
        )
        if flipped_probabilities is None:
            raise RuntimeError('flipped model output is missing semantic masks')
        flip_loss = F.l1_loss(
            probabilities,
            torch.flip(flipped_probabilities, dims=(-1,)),
        )
    total = (
        schedule['ce_weight'] * supervised['soft_ce']
        + schedule['dice_weight'] * supervised['dice_loss']
        + schedule['consistency_weight'] * consistency
        + schedule['flip_weight'] * flip_loss
    )
    token_aux = logits.new_zeros(())
    token_consistency = logits.new_zeros(())
    local_loss = logits.new_zeros(())
    region_reconstruction = logits.new_zeros(())
    diversity = logits.new_zeros(())
    token_logits = model_output.get('class_token_logits')
    if token_logits is not None and labels is not None:
        token_aux = _mixed_token_loss(
            token_logits, mixed, labels, labels_a, labels_b, lam
        )
        consistency_output = (
            flipped_output if flipped_output is not None else perturbed_output
        )
        if consistency_output is not None and consistency_output.get(
                'class_token_logits') is not None:
            token_consistency = symmetric_logits_kl(
                token_logits, consistency_output['class_token_logits']
            )
        diversity = attention_diversity_loss(
            model_output.get('class_attention_maps')
        )
    local_logits = model_output.get('local_mask_logits') or []
    if local_logits:
        local_losses = [semantic_mask_losses(item, targets) for item in local_logits]
        local_loss = sum(item['soft_ce'] + item['dice_loss'] for item in local_losses) / len(local_losses)
    reconstruction = reconstruction_loss(model_output.get('mask_reconstruction'))
    if reconstruction is not None:
        region_reconstruction = reconstruction
    total = total + (
        schedule['v3_token_weight'] * token_aux
        + schedule['v3_consistency_weight'] * token_consistency
        + schedule['v3_local_weight'] * local_loss
        + schedule['v3_reconstruction_weight'] * region_reconstruction
        + schedule['v3_diversity_weight'] * diversity
    )
    valence_cls = logits.new_zeros(())
    valence_consistency = logits.new_zeros(())
    valence_area = logits.new_zeros(())
    valence_schedule = None
    if getattr(args, 'mask_mode', 'none') == 'semantic_v4':
        valence_logits = model_output.get('valence_logits')
        valence_mask_logits = model_output.get('valence_mask_logits')
        valence_probabilities = model_output.get('valence_mask_probabilities')
        if any(item is None for item in (
                valence_logits, valence_mask_logits, valence_probabilities)):
            raise RuntimeError('Mask-V4 output is missing valence predictions')
        valence_targets, valence_valid_mass = mixed_valence_targets(
            labels,
            mixed=mixed,
            labels_a=labels_a,
            labels_b=labels_b,
            lam=lam,
            fear_weight=getattr(args, 'valence_minority_weight_fear', 2.0),
            disgust_weight=getattr(
                args, 'valence_minority_weight_disgust', 1.5
            ),
        )
        valence_cls = valence_classification_loss(
            valence_logits,
            valence_targets,
            valence_valid_mass,
            margin=getattr(args, 'valence_margin', 0.20),
        )
        valence_area = valence_area_loss(
            valence_probabilities,
            probabilities,
            valence_targets,
            valence_valid_mass,
            target_ratio=getattr(args, 'valence_topk_ratio', 0.25),
        )
        valence_schedule = valence_training_schedule(args)
        if valence_schedule['consistency_weight'] > 0.0:
            if flipped_output is None:
                raise RuntimeError(
                    'Mask-V4 consistency requires a horizontally flipped output'
                )
            flipped_valence_logits = flipped_output.get('valence_mask_logits')
            if flipped_valence_logits is None:
                raise RuntimeError('flipped Mask-V4 output has no valence mask')
            foreground = probabilities[:, 1:].sum(
                dim=1, keepdim=True
            ).clamp(0.0, 1.0)
            valence_consistency = valence_map_consistency_loss(
                valence_mask_logits, flipped_valence_logits, foreground
            )
        total = total + (
            valence_schedule['classification_weight'] * valence_cls
            + valence_schedule['consistency_weight'] * valence_consistency
            + valence_schedule['area_weight'] * valence_area
        )
    return total, {
        'mask_soft_ce': supervised['soft_ce'],
        'mask_dice_loss': supervised['dice_loss'],
        'mask_ebst_consistency': consistency,
        'mask_flip_loss': flip_loss,
        'mask_fusion_strength': logits.new_tensor(
            schedule['fusion_strength']
        ),
        'mask_effective_ce_weight': logits.new_tensor(
            schedule['ce_weight']
        ),
        'mask_effective_dice_weight': logits.new_tensor(
            schedule['dice_weight']
        ),
        'mask_effective_consistency_weight': logits.new_tensor(
            schedule['consistency_weight']
        ),
        'mask_v3_token_aux': token_aux,
        'mask_v3_token_consistency': token_consistency,
        'mask_v3_local_loss': local_loss,
        'mask_v3_reconstruction': region_reconstruction,
        'mask_v3_diversity': diversity,
        'valence_classification_loss': valence_cls,
        'valence_consistency_loss': valence_consistency,
        'valence_area_loss': valence_area,
        'valence_fusion_strength': logits.new_tensor(
            valence_schedule['fusion_strength']
            if valence_schedule is not None else 0.0
        ),
    }


class SemanticMaskMetricAccumulator:
    """Accumulate Dice and predicted/teacher region areas over validation."""

    def __init__(self, num_classes=MASK_CLASSES):
        self.num_classes = num_classes
        self.intersection = torch.zeros(num_classes, dtype=torch.float64)
        self.predicted = torch.zeros(num_classes, dtype=torch.float64)
        self.teacher = torch.zeros(num_classes, dtype=torch.float64)
        self.valid_pixels = 0.0

    @torch.no_grad()
    def update(self, logits, targets):
        targets = resize_semantic_targets(targets, logits.shape[-2:])
        valid = targets.sum(dim=1).gt(0.5)
        teacher = targets.argmax(dim=1)
        predicted = logits.argmax(dim=1)
        self.valid_pixels += float(valid.sum().cpu())
        for class_index in range(self.num_classes):
            teacher_class = teacher.eq(class_index) & valid
            predicted_class = predicted.eq(class_index) & valid
            self.intersection[class_index] += float(
                (teacher_class & predicted_class).sum().cpu()
            )
            self.teacher[class_index] += float(teacher_class.sum().cpu())
            self.predicted[class_index] += float(predicted_class.sum().cpu())

    def compute(self):
        denominator = self.predicted + self.teacher
        dice = torch.where(
            denominator > 0,
            2.0 * self.intersection / denominator,
            torch.zeros_like(denominator),
        )
        valid = max(1.0, self.valid_pixels)
        teacher_area = self.teacher / valid
        predicted_area = self.predicted / valid
        relative_deviation = torch.where(
            teacher_area > 0,
            (predicted_area - teacher_area).abs() / teacher_area,
            torch.zeros_like(teacher_area),
        )
        return {
            'mask_dice': dice.numpy(),
            'mask_mouth_dice': float(dice[3]),
            'mask_upper_face_dice': float(dice[2]),
            'mask_teacher_area': teacher_area.numpy(),
            'mask_predicted_area': predicted_area.numpy(),
            'mask_area_relative_deviation': relative_deviation.numpy(),
            'mask_max_foreground_area_deviation': float(
                relative_deviation[1:].max()
            ),
        }


class ValenceMetricAccumulator:
    """Validation metrics for image-level valence and foreground response area."""

    def __init__(self, target_ratio=0.25):
        self.target_ratio = float(target_ratio)
        self.correct = torch.zeros(2, dtype=torch.float64)
        self.total = torch.zeros(2, dtype=torch.float64)
        self.response_area = 0.0
        self.samples = 0

    @torch.no_grad()
    def update(self, valence_logits, valence_probabilities,
               semantic_probabilities, labels):
        targets, valid, _weights = valence_targets_from_labels(labels)
        usable = valid.gt(0)
        if usable.any():
            target_classes = targets.argmax(dim=1)
            predictions = valence_logits.argmax(dim=1)
            for class_index in range(2):
                selected = usable & target_classes.eq(class_index)
                self.correct[class_index] += float(
                    (predictions.eq(class_index) & selected).sum().cpu()
                )
                self.total[class_index] += float(selected.sum().cpu())
            foreground = semantic_probabilities[:, 1:].sum(
                dim=1, keepdim=True
            ).clamp(0.0, 1.0)
            raw_probability = valence_probabilities / foreground.clamp_min(1e-6)
            target_probability = raw_probability.gather(
                1,
                target_classes.view(-1, 1, 1, 1).expand(
                    -1, 1, raw_probability.shape[-2], raw_probability.shape[-1]
                ),
            )
            confident = F.relu(target_probability - 0.5) * 2.0
            area = (confident * foreground).sum(dim=(-2, -1)) / (
                foreground.sum(dim=(-2, -1)).clamp_min(1.0)
            )
            self.response_area += float(area[usable].sum().cpu())
            self.samples += int(usable.sum().cpu())

    def compute(self):
        class_accuracy = torch.where(
            self.total > 0,
            self.correct / self.total,
            torch.zeros_like(self.total),
        )
        total = self.total.sum().clamp_min(1.0)
        accuracy = self.correct.sum() / total
        mean_area = self.response_area / max(1, self.samples)
        return {
            'valence_accuracy': float(100.0 * accuracy),
            'valence_positive_accuracy': float(100.0 * class_accuracy[0]),
            'valence_negative_accuracy': float(100.0 * class_accuracy[1]),
            'valence_response_area': float(mean_area),
            'valence_area_relative_deviation': float(
                abs(mean_area - self.target_ratio) / max(self.target_ratio, 1e-6)
            ),
        }
