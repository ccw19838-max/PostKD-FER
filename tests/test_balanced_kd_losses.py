import pytest
import torch
import torch.nn.functional as F

from scripts.training.balanced_kd_losses import (
    bounded_target_distribution,
    bounded_target_kd_per_sample,
    dkd_components_per_sample,
    refined_kd_per_sample,
)


def test_standard_kd_decomposition_identity():
    generator = torch.Generator().manual_seed(18496)
    student = torch.randn(11, 7, generator=generator) * 2.0
    teacher = torch.randn(11, 7, generator=generator) * 2.0
    targets = torch.arange(11) % 7
    temperature = 4.0
    tckd, nckd = dkd_components_per_sample(
        student, teacher, targets, temperature
    )
    q = F.softmax(teacher / temperature, dim=1)
    q_y = q.gather(1, targets[:, None]).squeeze(1)
    ordinary_kd = temperature ** 2 * F.kl_div(
        F.log_softmax(student / temperature, dim=1), q, reduction='none'
    ).sum(dim=1)
    torch.testing.assert_close(
        tckd + (1.0 - q_y) * nckd, ordinary_kd, atol=2e-6, rtol=2e-5
    )


def test_bounded_distribution_matches_odds_cap_and_preserves_other_ratios():
    teacher = torch.tensor([
        [1.0, -1.0, 0.5, 2.0, -0.2, 0.1, 0.0],
    ]).repeat(7, 1)
    targets = torch.arange(7)
    counts = torch.tensor([1000, 10, 100, 400, 200, 50, 500])
    temperature, gamma, max_shift, tail_ratio = 4.0, 0.5, 0.1, 0.2
    original = F.softmax(teacher / temperature, dim=1)
    corrected = bounded_target_distribution(
        teacher, targets, temperature, counts,
        gamma=gamma, max_shift=max_shift, tail_ratio=tail_ratio,
    )
    original_y = original.gather(1, targets[:, None]).squeeze(1)
    corrected_y = corrected.gather(1, targets[:, None]).squeeze(1)
    weights = (counts.max() / counts).pow(gamma)
    boosted = weights * original_y / (1.0 - original_y + weights * original_y)
    tail = counts < tail_ratio * counts.max()
    expected_y = torch.where(
        tail, torch.minimum(boosted, original_y + max_shift), original_y
    )
    torch.testing.assert_close(corrected_y, expected_y)
    assert torch.all(corrected_y >= original_y - 1e-7)
    assert torch.all(corrected_y - original_y <= max_shift + 1e-7)
    assert torch.equal(corrected[~tail], original[~tail])
    # Class exactly at the threshold belongs to the unmodified group.
    assert not tail[4]
    torch.testing.assert_close(corrected.sum(dim=1), torch.ones(7))
    for row in torch.where(tail)[0]:
        others = torch.arange(7) != targets[row]
        expected_others = (
            original[row, others]
            * (1.0 - corrected_y[row]) / (1.0 - original_y[row])
        )
        torch.testing.assert_close(corrected[row, others], expected_others)


@pytest.mark.parametrize('gamma,max_shift', [(0.0, 0.1), (0.5, 0.0)])
def test_zero_correction_recovers_original_distribution_and_standard_kd(
        gamma, max_shift):
    generator = torch.Generator().manual_seed(7)
    teacher = torch.randn(4, 7, generator=generator)
    student = torch.randn(4, 7, generator=generator)
    targets = torch.tensor([1, 2, 3, 6])
    counts = [1000, 10, 20, 500, 300, 100, 700]
    temperature = 4.0
    q = F.softmax(teacher / temperature, dim=1)
    corrected = bounded_target_distribution(
        teacher, targets, temperature, counts,
        gamma=gamma, max_shift=max_shift,
    )
    assert torch.equal(corrected, q)
    actual = bounded_target_kd_per_sample(
        student, teacher, targets, temperature, counts,
        gamma=gamma, max_shift=max_shift,
    )
    expected = temperature ** 2 * F.kl_div(
        F.log_softmax(student / temperature, dim=1), q, reduction='none'
    ).sum(dim=1)
    torch.testing.assert_close(actual, expected)


def test_refined_kd_matches_dkd_when_teacher_is_correct():
    student = torch.tensor([
        [-1.0, 0.5, 3.0, 1.0], [2.0, -2.0, 0.0, 1.0],
    ])
    teacher = torch.tensor([
        [4.0, 1.0, -1.0, 0.0], [-2.0, 5.0, 0.0, 1.0],
    ])
    targets = torch.tensor([0, 1])
    alpha, beta, temperature = 1.0, 2.0, 4.0
    tckd, nckd = dkd_components_per_sample(
        student, teacher, targets, temperature
    )
    refined = refined_kd_per_sample(
        student, teacher, targets, temperature, alpha=alpha, beta=beta
    )
    torch.testing.assert_close(refined, alpha * tckd + beta * nckd)


def test_refined_mask_zero_or_one_remaining_class_has_zero_correlation():
    teacher = torch.tensor([
        [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
        [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
    ])
    student = torch.randn(2, 7, requires_grad=True)
    # Row zero masks every class; row one leaves only the last class.
    targets = torch.tensor([6, 5])
    loss = refined_kd_per_sample(
        student, teacher, targets, 4.0, alpha=0.0, beta=1.0
    )
    assert torch.equal(loss, torch.zeros(2))
    loss.sum().backward()
    assert torch.equal(student.grad, torch.zeros_like(student))
    full_loss = refined_kd_per_sample(student, teacher, targets, 4.0)
    assert torch.isfinite(full_loss).all()


def test_refined_correlation_does_not_constrain_masked_classes():
    teacher = torch.tensor([[5.0, 3.0, 1.0, -1.0]])
    student = torch.tensor([[-2.0, 0.0, 2.0, 1.0]], requires_grad=True)
    targets = torch.tensor([1])
    correlation = refined_kd_per_sample(
        student, teacher, targets, 4.0, alpha=0.0, beta=1.0
    )
    correlation.sum().backward()
    assert torch.equal(student.grad[:, :2], torch.zeros(1, 2))
    assert student.grad[:, 2:].abs().sum() > 0


def test_bounded_decoupled_uses_original_non_target_relation():
    student = torch.tensor([[1.0, -1.0, 0.0, 2.0]])
    teacher = torch.tensor([[-1.0, 0.5, 1.0, 0.0]])
    targets = torch.tensor([1])
    counts, temperature = [1000, 10, 500, 100], 4.0
    corrected = bounded_target_distribution(
        teacher, targets, temperature, counts
    )
    original_tckd, original_nckd = dkd_components_per_sample(
        student, teacher, targets, temperature
    )
    p = F.softmax(student / temperature, dim=1)
    p_y = p[:, 1:2]
    q_y = corrected[:, 1:2]
    corrected_target_loss = temperature ** 2 * F.kl_div(
        torch.cat((p_y, 1.0 - p_y), dim=1).log(),
        torch.cat((q_y, 1.0 - q_y), dim=1), reduction='none',
    ).sum(dim=1)
    actual = bounded_target_kd_per_sample(
        student, teacher, targets, temperature, counts,
        decoupled=True, alpha=0.5, beta=2.0,
    )
    torch.testing.assert_close(
        actual, 0.5 * corrected_target_loss + 2.0 * original_nckd
    )
    assert not torch.allclose(corrected_target_loss, original_tckd)


@pytest.mark.parametrize('mode', ['dkd', 'refined', 'bounded', 'decoupled'])
def test_losses_are_float32_nonnegative_with_finite_student_only_gradients(mode):
    generator = torch.Generator().manual_seed(2026)
    student = torch.randn(6, 7, generator=generator).half().requires_grad_()
    teacher = torch.randn(6, 7, generator=generator).half().requires_grad_()
    targets = torch.arange(6)
    counts = [1000, 10, 100, 400, 200, 50, 500]
    with torch.autocast('cpu', dtype=torch.bfloat16):
        if mode == 'dkd':
            target_loss, other_loss = dkd_components_per_sample(
                student, teacher, targets, 4.0
            )
            loss = target_loss + other_loss
        elif mode == 'refined':
            loss = refined_kd_per_sample(student, teacher, targets, 4.0)
        else:
            loss = bounded_target_kd_per_sample(
                student, teacher, targets, 4.0, counts,
                decoupled=mode == 'decoupled',
            )
    assert loss.shape == (6,)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss).all()
    assert (loss >= 0).all()
    loss.mean().backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert teacher.grad is None
    distribution = bounded_target_distribution(
        teacher, targets, 4.0, counts
    )
    assert distribution.dtype == torch.float32
    assert not distribution.requires_grad


def test_extreme_logits_remain_finite_with_saturated_target_probabilities():
    student = torch.tensor([
        [10000.0, -10000.0, -10000.0],
        [-10000.0, 10000.0, -10000.0],
    ], requires_grad=True)
    teacher = torch.tensor([
        [10000.0, -10000.0, -10000.0],
        [10000.0, -10000.0, -10000.0],
    ], requires_grad=True)
    targets = torch.tensor([0, 1])
    losses = []
    losses.extend(dkd_components_per_sample(student, teacher, targets, 4.0))
    losses.append(refined_kd_per_sample(student, teacher, targets, 4.0))
    for decoupled in (False, True):
        losses.append(bounded_target_kd_per_sample(
            student, teacher, targets, 4.0, [1000, 10, 100],
            decoupled=decoupled,
        ))
    for loss in losses:
        assert torch.isfinite(loss).all() and (loss >= 0).all()
    sum(loss.sum() for loss in losses).backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None
    corrected = bounded_target_distribution(
        teacher, targets, 4.0, [1000, 10, 100]
    )
    assert torch.isfinite(corrected).all()
    torch.testing.assert_close(corrected.sum(dim=1), torch.ones(2))
