"""Training-only logit losses for conservative long-tail KD experiments.

DKD and RLD are adapted from their published objectives. The bounded target
correction is an experimental combination, not a reproduction of either paper.
All functions detach the teacher, return per-sample values, and compute in
float32 so callers can safely use them inside an AMP training loop.
"""

import math

import torch
import torch.nn.functional as F


def _prepare(student_logits, teacher_logits, targets, temperature):
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError('student and teacher logits must have the same [B, C] shape')
    if student_logits.shape[1] < 2:
        raise ValueError('KD requires at least two classes')
    if student_logits.device != teacher_logits.device:
        raise ValueError('student and teacher logits must be on the same device')
    if targets.ndim != 1 or targets.shape[0] != student_logits.shape[0]:
        raise ValueError('targets must have shape [B]')
    if targets.dtype not in (torch.uint8, torch.int8, torch.int16,
                             torch.int32, torch.int64):
        raise ValueError('targets must contain integer class indices')
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError('temperature must be positive and finite')
    return (
        student_logits.float() / float(temperature),
        teacher_logits.detach().float() / float(temperature),
        targets.to(device=student_logits.device, dtype=torch.long),
    )


def _target_mask(logits, targets):
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(
        1, targets[:, None], True
    )


def _binary_log_probabilities(scaled_logits, targets):
    """Log probabilities of true class versus all remaining classes.

    Compute the second mass using logsumexp rather than 1 - softmax(y),
    which loses precision when the true class probability rounds to one.
    """
    log_probabilities = F.log_softmax(scaled_logits, dim=1)
    mask = _target_mask(scaled_logits, targets)
    target_log_probability = log_probabilities.gather(1, targets[:, None])
    other_log_probability = torch.logsumexp(
        log_probabilities.masked_fill(mask, -torch.inf), dim=1, keepdim=True
    )
    return torch.cat((target_log_probability, other_log_probability), dim=1)


def _kl_per_sample(student_log_probability, teacher_probability):
    # Analytic KL is nonnegative; float32 cancellation can produce tiny negatives.
    return F.kl_div(
        student_log_probability, teacher_probability, reduction='none'
    ).sum(dim=1).clamp_min(0.0)


def _non_target_kd(scaled_student, scaled_teacher, targets):
    mask = _target_mask(scaled_student, targets)
    teacher_probability = F.softmax(
        scaled_teacher.masked_fill(mask, -torch.inf), dim=1
    )
    student_log_probability = F.log_softmax(
        scaled_student.masked_fill(mask, -torch.inf), dim=1
    ).masked_fill(mask, 0.0)
    # Setting log p to zero at masked entries avoids KL(0 || 0) = 0 * inf.
    return _kl_per_sample(student_log_probability, teacher_probability)


def dkd_components_per_sample(student_logits, teacher_logits, targets,
                              temperature):
    """Return TCKD and NCKD, each shaped [B] and including temperature**2.

    Standard KL equals TCKD + (1 - teacher_probability[y]) * NCKD.
    Callers choose the weights of the decoupled objective independently.
    """
    student, teacher, targets = _prepare(
        student_logits, teacher_logits, targets, temperature
    )
    teacher_binary = _binary_log_probabilities(teacher, targets).exp()
    student_binary_log = _binary_log_probabilities(student, targets)
    scale = float(temperature) ** 2
    return (
        scale * _kl_per_sample(student_binary_log, teacher_binary),
        scale * _non_target_kd(student, teacher, targets),
    )


def _masked_correlation_per_sample(student, teacher, targets):
    target_teacher_logit = teacher.gather(1, targets[:, None])
    mask = teacher >= target_teacher_logit
    valid = (~mask).sum(dim=1) > 1
    # Keep a zero-valued student gradient when every sample is invalid.
    values = student.sum(dim=1) * 0.0
    if valid.any():
        valid_mask = mask[valid]
        teacher_probability = F.softmax(
            teacher[valid].masked_fill(valid_mask, -torch.inf), dim=1
        )
        student_log_probability = F.log_softmax(
            student[valid].masked_fill(valid_mask, -torch.inf), dim=1
        ).masked_fill(valid_mask, 0.0)
        values = values.clone()
        values[valid] = _kl_per_sample(
            student_log_probability, teacher_probability
        )
    return values


def refined_kd_per_sample(student_logits, teacher_logits, targets, temperature,
                          alpha=1.0, beta=1.0):
    """RLD sample-confidence and masked-correlation loss, shaped [B].

    Teacher maximum confidence supervises the student's true-class confidence.
    Correlation transfer excludes every class whose teacher logit is greater
    than or equal to the true-class logit. With zero or one remaining class,
    the correlation term is exactly zero.
    """
    if (not math.isfinite(float(alpha)) or not math.isfinite(float(beta))
            or alpha < 0 or beta < 0):
        raise ValueError('alpha and beta must be nonnegative and finite')
    student, teacher, targets = _prepare(
        student_logits, teacher_logits, targets, temperature
    )
    max_targets = teacher.argmax(dim=1)
    teacher_binary = _binary_log_probabilities(teacher, max_targets).exp()
    student_binary_log = _binary_log_probabilities(student, targets)
    confidence = _kl_per_sample(student_binary_log, teacher_binary)
    correlation = _masked_correlation_per_sample(student, teacher, targets)
    return float(temperature) ** 2 * (alpha * confidence + beta * correlation)


def bounded_target_distribution(teacher_logits, targets, temperature,
                                class_counts, gamma=0.5, max_shift=0.10,
                                tail_ratio=0.20):
    """Conservatively raise the true-class probability on tail-label samples.

    For tail labels (count_y < tail_ratio * max_count), boost only q_y using
    weight_y = (max_count / count_y)**gamma and cap its absolute increase by
    max_shift. Preserve the relative probabilities of all non-target classes.
    Every other label receives the unmodified teacher distribution.
    """
    if not math.isfinite(float(gamma)) or gamma < 0:
        raise ValueError('gamma must be nonnegative and finite')
    if not math.isfinite(float(max_shift)) or not 0 <= max_shift <= 1:
        raise ValueError('max_shift must be between zero and one')
    if not math.isfinite(float(tail_ratio)) or not 0 <= tail_ratio <= 1:
        raise ValueError('tail_ratio must be between zero and one')
    _, teacher, targets = _prepare(
        teacher_logits, teacher_logits, targets, temperature
    )
    counts = torch.as_tensor(
        class_counts, device=teacher.device, dtype=torch.float32
    )
    if counts.ndim != 1 or counts.numel() != teacher.shape[1]:
        raise ValueError('class_counts must have one value per class')
    if not torch.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('class_counts must be positive and finite')
    probabilities = F.softmax(teacher, dim=1)
    binary_log = _binary_log_probabilities(teacher, targets)
    target_probability = probabilities.gather(1, targets[:, None])
    target_counts = counts[targets]
    tail = target_counts < float(tail_ratio) * counts.max()
    log_weight = float(gamma) * (counts.max().log() - target_counts.log())
    # Odds-space computation avoids overflow from very large inverse counts.
    boosted = torch.sigmoid(
        binary_log[:, :1] - binary_log[:, 1:] + log_weight[:, None]
    )
    new_target = torch.minimum(
        torch.maximum(boosted, target_probability),
        (target_probability + float(max_shift)).clamp_max(1.0),
    )
    mask = _target_mask(teacher, targets)
    other_distribution = F.softmax(
        teacher.masked_fill(mask, -torch.inf), dim=1
    )
    corrected = other_distribution * (1.0 - new_target)
    corrected = corrected.scatter(1, targets[:, None], new_target)
    # Return precisely the original q for all unmodified samples.
    modified = tail & (gamma > 0) & (max_shift > 0)
    return torch.where(modified[:, None], corrected, probabilities).detach()


def bounded_target_kd_per_sample(student_logits, teacher_logits, targets,
                                 temperature, class_counts, gamma=0.5,
                                 max_shift=0.10, tail_ratio=0.20,
                                 decoupled=False, alpha=1.0, beta=1.0):
    """Return bounded-target KD [B], either full KL or decoupled target KD.

    Standard mode uses KL(q_corrected || p). Decoupled mode uses alpha times
    the corrected binary target KL plus beta times ORIGINAL-teacher NCKD.
    Both modes include temperature**2; alpha/beta apply only in decoupled mode.
    """
    if (not math.isfinite(float(alpha)) or not math.isfinite(float(beta))
            or alpha < 0 or beta < 0):
        raise ValueError('alpha and beta must be nonnegative and finite')
    student, teacher, targets = _prepare(
        student_logits, teacher_logits, targets, temperature
    )
    corrected = bounded_target_distribution(
        teacher_logits, targets, temperature, class_counts,
        gamma=gamma, max_shift=max_shift, tail_ratio=tail_ratio,
    )
    scale = float(temperature) ** 2
    if not decoupled:
        return scale * _kl_per_sample(F.log_softmax(student, dim=1), corrected)
    mask = _target_mask(teacher, targets)
    corrected_binary = torch.cat((
        corrected.gather(1, targets[:, None]),
        corrected.masked_fill(mask, 0.0).sum(dim=1, keepdim=True),
    ), dim=1)
    target_loss = _kl_per_sample(
        _binary_log_probabilities(student, targets), corrected_binary
    )
    original_non_target_loss = _non_target_kd(student, teacher, targets)
    return scale * (alpha * target_loss + beta * original_non_target_loss)
