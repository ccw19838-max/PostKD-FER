"""Scoped same-image spatial distillation, without inference parameters."""

import math

import torch
import torch.nn as nn

from .region_attention_kd import RegionFeatureHookCollector, spatial_relation_kd_per_sample


SPATIAL_MODES = ('none', 'global_relation', 'facial_relation')


def spatial_kd_coefficient(args):
    mode = getattr(args, 'spatial_kd_mode', 'none')
    weight = float(getattr(args, 'spatial_kd_weight', 0.0))
    warmup = int(getattr(args, 'spatial_kd_warmup_epochs', 5))
    if mode not in SPATIAL_MODES or not math.isfinite(weight) or weight < 0 or warmup < 0:
        raise ValueError('invalid spatial KD mode, weight or warmup')
    if mode == 'none' or weight == 0:
        return 0.0
    epoch = int(getattr(args, 'training_epoch_index', 0))
    return weight * min(1.0, (epoch + 1) / warmup) if warmup else weight


def _teacher_output(teacher, images):
    output = teacher(images)
    if isinstance(output, dict):
        return output['logits']
    if isinstance(output, (list, tuple)):
        return output[0]
    return output


def _poster_module(teacher):
    # AffectNet remaps logits with TeacherLabelPermute. Capture its underlying
    # POSTER maps while using the wrapper's correctly permuted logit output.
    seen = set()
    while not all(hasattr(teacher, name) for name in ('ffn1', 'ffn2', 'ffn3')):
        if id(teacher) in seen:
            raise ValueError('cyclic teacher wrapper')
        seen.add(id(teacher))
        if isinstance(getattr(teacher, 'teacher', None), nn.Module):
            teacher = teacher.teacher
        elif isinstance(teacher, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
            teacher = teacher.module
        else:
            raise ValueError('spatial KD requires a POSTER teacher with ffn1/2/3')
    return teacher


def spatial_kd_forward_pair(student, teacher, images, mode='none', student_kwargs=None):
    """Forward both networks once on exactly the same already-mixed image.

    The caller supplies its existing autocast context. Teacher forward is
    detached; student backbone maps retain gradients. Temporary hooks close
    before returning, so later auxiliary/flip forwards cannot replace maps.
    ``none`` does not inspect teacher internals or register any hooks.
    """
    if mode not in SPATIAL_MODES:
        raise ValueError('unsupported spatial KD mode')
    kwargs = dict(student_kwargs or {})
    kwargs['return_dict'] = True
    if mode == 'none':
        with torch.no_grad():
            logits = _teacher_output(teacher, images) if teacher is not None else None
        return student(images, **kwargs), logits, None
    if teacher is None:
        raise ValueError('spatial KD requires a teacher')
    with torch.no_grad():
        with RegionFeatureHookCollector(_poster_module(teacher), source='teacher') as capture:
            logits = _teacher_output(teacher, images)
            teacher_maps = capture.maps
    with RegionFeatureHookCollector(student, source='student') as capture:
        output = student(images, **kwargs)
        student_maps = capture.maps
    region_mode = 'global' if mode == 'global_relation' else 'facial_regions'
    errors = [spatial_relation_kd_per_sample(s, t, mode=region_mode)
              for s, t in zip(student_maps, teacher_maps)]
    return output, logits, torch.stack(errors, dim=1).mean(dim=1)


def spatial_gradient_diagnostic(base_loss, spatial_loss, parameters, gradient_scale=1.0):
    """Read train-batch gradient norms without changing .grad or optimizer.

    This diagnostic neither changes weights nor chooses a loss coefficient.
    Invoke only once after the backbone has been unfrozen. The graph remains
    available for the ordinary optimizer backward that follows.
    """
    parameters = [p for p in parameters if p.requires_grad]
    if not math.isfinite(gradient_scale) or gradient_scale <= 0:
        raise ValueError('gradient diagnostic scale must be positive and finite')
    if not parameters or not spatial_loss.requires_grad:
        return {'available': False}
    base_grad = torch.autograd.grad(base_loss * gradient_scale, parameters, retain_graph=True, allow_unused=True)
    relation_grad = torch.autograd.grad(spatial_loss * gradient_scale, parameters, retain_graph=True, allow_unused=True)
    base_square = spatial_loss.new_zeros((), dtype=torch.float32)
    relation_square = base_square.clone()
    product = base_square.clone()
    for first, second in zip(base_grad, relation_grad):
        first = first.float() / gradient_scale if first is not None else None
        second = second.float() / gradient_scale if second is not None else None
        if first is not None:
            base_square = base_square + first.float().square().sum()
        if second is not None:
            relation_square = relation_square + second.float().square().sum()
        if first is not None and second is not None:
            product = product + (first.float() * second.float()).sum()
    first_norm, second_norm = base_square.sqrt(), relation_square.sqrt()
    if not bool(torch.isfinite(first_norm) & torch.isfinite(second_norm)):
        return {'available': False, 'reason': 'nonfinite diagnostic gradient',
                'gradient_scale': gradient_scale}
    return {'available': True, 'base_gradient_norm': float(first_norm.detach()),
            'relation_gradient_norm': float(second_norm.detach()),
            'relation_to_base_norm_ratio': float((second_norm / first_norm.clamp_min(1e-12)).detach()),
            'gradient_cosine': float((product / (first_norm * second_norm).clamp_min(1e-12)).detach()),
            'parameters_with_prior_grad': sum(p.grad is not None for p in parameters),
            'gradient_scale': gradient_scale}
