import pytest
import torch
from torch import nn
import torch.nn.functional as F

from scripts.training.region_attention_kd import (
    FACIAL_REGION_BOXES,
    RegionFeatureHookCollector,
    region_attention_kd_per_sample,
    spatial_relation_kd_per_sample,
)


def _random_maps(shape, seed, requires_grad=False):
    return torch.randn(
        shape, generator=torch.Generator().manual_seed(seed),
        requires_grad=requires_grad,
    )


def test_global_loss_matches_channel_energy_definition():
    student = _random_maps((3, 2, 4, 7), 1)
    teacher = _random_maps((3, 5, 4, 7), 2)
    s = F.normalize(student.square().mean(1).flatten(1), dim=1)
    t = F.normalize(teacher.square().mean(1).flatten(1), dim=1)
    expected = (s - t).square().sum(1)
    actual = region_attention_kd_per_sample(student, teacher)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == (3,)


def test_regional_loss_matches_three_fixed_box_distances():
    student = _random_maps((2, 3, 10, 20), 3)
    teacher = _random_maps((2, 7, 10, 20), 4)
    # These exact grids have integer region boundaries, independently specified.
    boxes = ((slice(0, 4), slice(0, 20)),
             (slice(3, 7), slice(5, 15)),
             (slice(5, 10), slice(3, 17)))
    distances = []
    for rows, columns in boxes:
        s = F.normalize(student.square().mean(1)[:, rows, columns].flatten(1), dim=1)
        t = F.normalize(teacher.square().mean(1)[:, rows, columns].flatten(1), dim=1)
        distances.append((s - t).square().sum(1))
    expected = torch.stack(distances).mean(0)
    actual = region_attention_kd_per_sample(student, teacher, mode='facial_regions')
    torch.testing.assert_close(actual, expected)
    assert tuple(name for name, _ in FACIAL_REGION_BOXES) == ('eyes', 'nose', 'mouth')


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_teacher_resize_matches_explicit_feature_resize(mode):
    student = _random_maps((2, 3, 7, 4), 5)
    teacher = _random_maps((2, 8, 14, 9), 6)
    resized = F.interpolate(teacher, size=(7, 4), mode='bilinear', align_corners=False)
    actual = region_attention_kd_per_sample(student, teacher, mode)
    expected = region_attention_kd_per_sample(student, resized, mode)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_positive_scaling_and_channel_repetition_leave_loss_unchanged(mode):
    student = _random_maps((3, 2, 7, 7), 7)
    teacher = _random_maps((3, 5, 7, 7), 8)
    original = region_attention_kd_per_sample(student, teacher, mode)
    student_scale = torch.tensor([0.25, 2.0, 9.0]).view(3, 1, 1, 1)
    teacher_scale = torch.tensor([3.0, 0.5, 5.0]).view(3, 1, 1, 1)
    scaled = region_attention_kd_per_sample(
        (student * student_scale).repeat(1, 4, 1, 1),
        teacher * teacher_scale, mode,
    )
    torch.testing.assert_close(scaled, original, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
@pytest.mark.parametrize('height,width', [(1, 1), (4, 4), (4, 7), (7, 4), (7, 7), (14, 14), (28, 28)])
def test_zero_maps_and_regions_are_finite_at_small_and_pyramid_sizes(mode, height, width):
    student = torch.zeros(2, 3, height, width, requires_grad=True)
    teacher = torch.zeros(2, 5, height, width, requires_grad=True)
    both_zero = region_attention_kd_per_sample(student, teacher, mode)
    assert torch.equal(both_zero, torch.zeros(2))
    one_zero = region_attention_kd_per_sample(student, teacher + 1.0, mode)
    torch.testing.assert_close(one_zero, torch.ones(2))
    (both_zero + one_zero).sum().backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_float32_amp_computation_detaches_teacher_and_preserves_student_gradients(mode):
    student = _random_maps((3, 4, 7, 7), 9).half().requires_grad_()
    teacher = _random_maps((3, 8, 14, 14), 10).half().requires_grad_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss = region_attention_kd_per_sample(student, teacher, mode)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss).all() and torch.all(loss >= 0.0)
    loss.mean().backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert student.grad.abs().sum() > 0.0
    assert teacher.grad is None


def test_invalid_loss_inputs_are_rejected():
    maps = torch.ones(2, 3, 4, 4)
    with pytest.raises(ValueError, match='mode'):
        region_attention_kd_per_sample(maps, maps, 'landmark')
    with pytest.raises(ValueError, match='shape'):
        region_attention_kd_per_sample(maps.flatten(2), maps)
    with pytest.raises(ValueError, match='batch'):
        region_attention_kd_per_sample(maps, maps[:1])
    with pytest.raises(ValueError, match='nonempty'):
        region_attention_kd_per_sample(maps[:, :, :0], maps)
    with pytest.raises(ValueError, match='floating'):
        region_attention_kd_per_sample(maps.long(), maps)


def test_relation_matches_manual_cosines_and_excludes_self_pairs():
    # Channel energy is identical, but the token relationships differ.
    student = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]],
                             [[0.0, 0.0], [1.0, 1.0]]]])
    teacher = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]],
                             [[0.0, 1.0], [0.0, 1.0]]]])
    assert torch.equal(region_attention_kd_per_sample(student, teacher), torch.zeros(1))
    torch.testing.assert_close(
        spatial_relation_kd_per_sample(student, teacher), torch.tensor([2.0 / 3.0])
    )
    # A diagonal discrepancy from the zero token must not enter the objective.
    student = torch.tensor([[[[0.0, 1.0]], [[0.0, 0.0]]]])
    teacher = torch.tensor([[[[1.0, 1.0]], [[0.0, 0.0]]]])
    torch.testing.assert_close(
        spatial_relation_kd_per_sample(student, teacher), torch.ones(1)
    )


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_relation_is_invariant_to_scaling_and_independent_channel_rotations(mode):
    student = _random_maps((2, 3, 28, 21), 20)
    teacher = _random_maps((2, 7, 28, 21), 21)
    expected = spatial_relation_kd_per_sample(student, teacher, mode)
    student_rotation, _ = torch.linalg.qr(_random_maps((1, 1, 3, 3), 22)[0, 0])
    teacher_rotation, _ = torch.linalg.qr(_random_maps((1, 1, 7, 7), 23)[0, 0])
    rotated_student = torch.einsum('ij,bjhw->bihw', student_rotation, student)
    rotated_teacher = torch.einsum('ij,bjhw->bihw', teacher_rotation, teacher)
    student_scale = torch.tensor([0.25, 8.0]).view(2, 1, 1, 1)
    teacher_scale = torch.tensor([3.0, 0.5]).view(2, 1, 1, 1)
    actual = spatial_relation_kd_per_sample(
        rotated_student * student_scale, rotated_teacher * teacher_scale, mode
    )
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=2e-6)
    assert actual.shape == (2,)


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_relation_amp_uses_float32_and_keeps_only_student_gradients(mode):
    student = _random_maps((2, 3, 7, 5), 24).half().requires_grad_()
    teacher = _random_maps((2, 9, 14, 10), 25).half().requires_grad_()
    reference = spatial_relation_kd_per_sample(student, teacher, mode)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        actual = spatial_relation_kd_per_sample(student, teacher, mode)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference, atol=0.0, rtol=0.0)
    assert torch.isfinite(actual).all() and torch.all(actual >= 0.0)
    actual.mean().backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert student.grad.abs().sum() > 0.0
    assert teacher.grad is None


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_relation_one_pixel_has_exact_zero_loss_and_gradient(mode):
    student = _random_maps((2, 3, 1, 1), 26, requires_grad=True)
    teacher = _random_maps((2, 7, 1, 1), 27, requires_grad=True)
    loss = spatial_relation_kd_per_sample(student, teacher, mode)
    assert torch.equal(loss, torch.zeros(2))
    loss.sum().backward()
    assert torch.equal(student.grad, torch.zeros_like(student))
    assert teacher.grad is None


@pytest.mark.parametrize('mode', ['global', 'facial_regions'])
def test_relation_zero_maps_remain_finite(mode):
    student = torch.zeros(2, 3, 4, 4, requires_grad=True)
    teacher = torch.ones(2, 7, 4, 4, requires_grad=True)
    actual = spatial_relation_kd_per_sample(student, teacher, mode)
    torch.testing.assert_close(actual, torch.ones(2))
    both_zero = spatial_relation_kd_per_sample(student, teacher * 0.0, mode)
    assert torch.equal(both_zero, torch.zeros(2))
    (actual + both_zero).sum().backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


def test_relation_global_pooling_and_teacher_resize_match_explicit_operations():
    student = _random_maps((2, 3, 28, 20), 28)
    teacher = _random_maps((2, 8, 14, 10), 29)
    resized_teacher = F.interpolate(
        teacher, size=student.shape[-2:], mode='bilinear', align_corners=False
    )
    actual = spatial_relation_kd_per_sample(student, teacher)
    expected = spatial_relation_kd_per_sample(
        F.adaptive_avg_pool2d(student, (14, 14)),
        F.adaptive_avg_pool2d(resized_teacher, (14, 14)),
    )
    torch.testing.assert_close(actual, expected)


def test_relation_regional_loss_matches_explicit_crops():
    student = _random_maps((2, 3, 10, 20), 30)
    teacher = _random_maps((2, 7, 10, 20), 31)
    boxes = ((slice(0, 4), slice(0, 20)),
             (slice(3, 7), slice(5, 15)),
             (slice(5, 10), slice(3, 17)))
    expected = torch.stack([
        spatial_relation_kd_per_sample(student[:, :, rows, columns],
                                       teacher[:, :, rows, columns])
        for rows, columns in boxes
    ]).mean(0)
    actual = spatial_relation_kd_per_sample(student, teacher, 'facial_regions')
    torch.testing.assert_close(actual, expected)


def test_relation_rejects_invalid_inputs():
    maps = torch.ones(2, 3, 4, 4)
    with pytest.raises(ValueError, match='mode'):
        spatial_relation_kd_per_sample(maps, maps, 'landmark')
    with pytest.raises(ValueError, match='batch'):
        spatial_relation_kd_per_sample(maps, maps[:1])
    with pytest.raises(ValueError, match='floating'):
        spatial_relation_kd_per_sample(maps.long(), maps)


class _NHWCFeature(nn.Module):
    def forward(self, value):
        return value.permute(0, 2, 3, 1) * 1.1


class _Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 1)
        self.conv2 = nn.Conv2d(3, 6, 1)
        self.conv3 = nn.Conv2d(3, 8, 1)
        self.ffn1 = _NHWCFeature()
        self.ffn2 = _NHWCFeature()
        self.ffn3 = _NHWCFeature()
        self.skip_last = False
        self.fail = False

    def forward(self, value):
        outputs = []
        for index in range(1, 4):
            if index == 3 and self.skip_last:
                break
            feature = getattr(self, f'conv{index}')(
                F.adaptive_avg_pool2d(value, (8 // index, 8 // index))
            )
            outputs.append(getattr(self, f'ffn{index}')(feature))
            if self.fail:
                raise RuntimeError('forward failed')
        return sum(output.mean() for output in outputs)


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 5, 1)

    def forward(self, value):
        feature = self.conv(value)
        return tuple(F.adaptive_avg_pool2d(feature, size) for size in (7, 5, 4))


class _Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _Backbone()

    def forward(self, value):
        return self.backbone(value)[-1].mean((2, 3))


def _hook_counts(model):
    return tuple((len(module._forward_hooks), len(module._forward_pre_hooks))
                 for module in model.modules())


def test_collectors_convert_teacher_layout_and_keep_student_gradient_graph():
    teacher, student = _Teacher(), _Student()
    inputs = _random_maps((2, 3, 12, 12), 11)
    teacher_counts, student_counts = _hook_counts(teacher), _hook_counts(student)
    with RegionFeatureHookCollector(teacher) as teacher_capture, \
            RegionFeatureHookCollector(student, source='student') as student_capture:
        teacher(inputs)
        student(inputs)
        teacher_maps, student_maps = teacher_capture.maps, student_capture.maps
        assert [value.shape[1] for value in teacher_maps] == [4, 6, 8]
        assert [value.shape[-1] for value in teacher_maps] == [8, 4, 2]
        assert all(not value.requires_grad for value in teacher_maps)
        assert all(value.requires_grad for value in student_maps)
        loss = sum(region_attention_kd_per_sample(s, t).mean()
                   for s, t in zip(student_maps, teacher_maps))
        loss.backward()
        assert student.backbone.conv.weight.grad.abs().sum() > 0.0
        assert all(parameter.grad is None for parameter in teacher.parameters())
    assert _hook_counts(teacher) == teacher_counts
    assert _hook_counts(student) == student_counts
    assert not teacher_capture._maps and not student_capture._maps
    with pytest.raises(RuntimeError, match='not been captured'):
        _ = teacher_capture.maps


@pytest.mark.parametrize('explicit', [False, True])
def test_teacher_pre_norm_capture_is_explicit_nchw_and_detached(explicit):
    teacher = _Teacher()
    inputs = _random_maps((2, 3, 12, 12), 12)
    kwargs = dict(source='teacher_pre_norm') if not explicit else dict(
        source='teacher', capture_modules=('conv1', 'conv2', 'conv3'),
        capture_layout='NCHW',
    )
    with RegionFeatureHookCollector(teacher, **kwargs) as capture:
        teacher(inputs)
        maps = capture.maps
        for index, value in enumerate(maps, start=1):
            expected = getattr(teacher, f'conv{index}')(
                F.adaptive_avg_pool2d(inputs, (8 // index, 8 // index))
            )
            torch.testing.assert_close(value, expected)
            assert not value.requires_grad


def test_collector_clears_old_forward_and_can_be_reused():
    teacher = _Teacher()
    capture = RegionFeatureHookCollector(teacher)
    inputs = _random_maps((2, 3, 12, 12), 13)
    counts = _hook_counts(teacher)
    with capture:
        teacher(inputs)
        first = capture.maps[0]
        teacher(inputs + 2.0)
        assert not torch.equal(first, capture.maps[0])
        teacher.skip_last = True
        teacher(inputs)
        with pytest.raises(RuntimeError, match='not been captured'):
            _ = capture.maps
        with pytest.raises(RuntimeError, match='already active'):
            capture.__enter__()
    teacher.skip_last = False
    with capture:
        teacher(inputs)
        assert len(capture.maps) == 3
    assert _hook_counts(teacher) == counts


def test_collector_exception_removes_own_hooks_but_keeps_external_hook():
    teacher = _Teacher()
    external_calls = []
    handle = teacher.ffn1.register_forward_hook(
        lambda module, inputs, output: external_calls.append(output.shape)
    )
    counts = _hook_counts(teacher)
    capture = RegionFeatureHookCollector(teacher)
    teacher.fail = True
    with pytest.raises(RuntimeError, match='forward failed'):
        with capture:
            teacher(torch.ones(1, 3, 12, 12))
    assert _hook_counts(teacher) == counts
    assert not capture._maps and not capture._handles
    assert len(external_calls) == 1
    handle.remove()


def test_invalid_collector_configuration_leaves_no_hooks():
    teacher = _Teacher()
    counts = _hook_counts(teacher)
    with pytest.raises(ValueError, match='explicit layout'):
        RegionFeatureHookCollector(teacher, capture_modules=('conv1', 'conv2', 'conv3'))
    with pytest.raises(ValueError, match='not found'):
        with RegionFeatureHookCollector(
                teacher, capture_modules=('ffn1', 'ffn2', 'missing'), capture_layout='NHWC'):
            pass
    with pytest.raises(ValueError, match='three names'):
        RegionFeatureHookCollector(teacher, capture_modules=('ffn1',), capture_layout='NHWC')
    with pytest.raises(ValueError, match='backbone'):
        RegionFeatureHookCollector(teacher, source='student', capture_modules=('conv1',))
    assert _hook_counts(teacher) == counts
