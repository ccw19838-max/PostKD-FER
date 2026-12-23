from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.training.region_attention_kd import spatial_relation_kd_per_sample
from scripts.training.spatial_kd_integration import (
    spatial_gradient_diagnostic,
    spatial_kd_coefficient,
    spatial_kd_forward_pair,
)
from scripts.training.train_mfer_distillation import (
    TeacherLabelPermute,
    affectnet_to_project_permutation,
    distillation_retention_eligible,
    distillation_selection_score,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def hook_inventory(model):
    return {
        name: (len(module._forward_hooks), len(module._forward_pre_hooks))
        for name, module in model.named_modules()
    }


class GenericStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3, 7)
        self.calls = 0
        self.image_object = None

    def forward(self, images, return_dict=False, extra=None):
        self.calls += 1
        self.image_object = images
        logits = self.classifier(images.mean((2, 3)))
        return {'logits': logits, 'extra': extra, 'scale_logits': []}


class GenericTeacher(nn.Module):
    def __init__(self, output_type='tensor'):
        super().__init__()
        self.classifier = nn.Linear(3, 7)
        self.output_type = output_type
        self.calls = 0
        self.image_object = None

    def forward(self, images):
        self.calls += 1
        self.image_object = images
        logits = self.classifier(images.mean((2, 3)))
        if self.output_type == 'dict':
            return {'logits': logits}
        if self.output_type == 'tuple':
            return logits, 'unused'
        return logits


class NHWCFeatureFFN(nn.Module):
    def __init__(self, channels, spatial_size):
        super().__init__()
        self.conv = nn.Conv2d(3, channels, 1)
        self.norm = nn.LayerNorm(channels)
        self.spatial_size = spatial_size
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        resized = F.adaptive_avg_pool2d(images, self.spatial_size)
        return self.norm(self.conv(resized).permute(0, 2, 3, 1))


class TinyPoster(nn.Module):
    def __init__(self, fail=False, native_logits=False):
        super().__init__()
        self.ffn1 = NHWCFeatureFFN(5, 8)
        self.ffn2 = NHWCFeatureFFN(7, 4)
        self.ffn3 = NHWCFeatureFFN(9, 2)
        self.classifier = nn.Linear(21, 7)
        self.native_logits = native_logits
        self.fail = fail
        self.calls = 0
        self.image_object = None
        self.last_maps = None

    def forward(self, images):
        self.calls += 1
        self.image_object = images
        first, second = self.ffn1(images), self.ffn2(images)
        if self.fail:
            raise RuntimeError('intentional teacher failure')
        third = self.ffn3(images)
        self.last_maps = [first, second, third]
        pooled = torch.cat([value.mean((1, 2)) for value in self.last_maps], dim=1)
        logits = self.classifier(pooled)
        if self.native_logits:
            return torch.arange(7, dtype=logits.dtype).expand(len(images), 7)
        return logits


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(3, channels, 1) for channels in (6, 10, 14))

    def forward(self, images):
        return [projection(F.adaptive_avg_pool2d(images, size))
                for projection, size in zip(self.projections, (8, 4, 2))]


class TinyStudent(nn.Module):
    def __init__(self, fail=False):
        super().__init__()
        self.backbone = TinyBackbone()
        self.classifier = nn.Linear(30, 7)
        self.calls = 0
        self.fail = fail
        self.image_object = None
        self.last_maps = None

    def forward(self, images, return_dict=False, extra=None):
        self.calls += 1
        self.image_object = images
        self.last_maps = self.backbone(images)
        if self.fail:
            raise RuntimeError('intentional student failure')
        features = torch.cat([value.mean((2, 3)) for value in self.last_maps], dim=1)
        logits = self.classifier(features)
        return {'logits': logits, 'features': features, 'scale_logits': [], 'extra': extra}


@pytest.mark.parametrize('output_type', ['tensor', 'dict', 'tuple'])
def test_default_path_matches_ordinary_forwards_without_inspecting_or_hooking_teacher(output_type):
    student, teacher = GenericStudent(), GenericTeacher(output_type)
    images = torch.randn(2, 3, 8, 8)
    before_student, before_teacher = hook_inventory(student), hook_inventory(teacher)
    output, targets, relation = spatial_kd_forward_pair(
        student, teacher, images, student_kwargs={'extra': 'retained'}
    )
    assert student.calls == teacher.calls == 1
    assert student.image_object is images and teacher.image_object is images
    assert relation is None and output['extra'] == 'retained'
    assert torch.equal(output['logits'], student.classifier(images.mean((2, 3))))
    assert torch.equal(targets, teacher.classifier(images.mean((2, 3))))
    assert not targets.requires_grad
    assert hook_inventory(student) == before_student
    assert hook_inventory(teacher) == before_teacher


def test_default_path_supports_no_teacher_and_does_not_require_a_backbone():
    student = GenericStudent()
    output, targets, relation = spatial_kd_forward_pair(student, None, torch.randn(2, 3, 8, 8))
    assert output['logits'].shape == (2, 7)
    assert targets is None and relation is None and student.calls == 1


@pytest.mark.parametrize('mode,relation_mode', [
    ('global_relation', 'global'), ('facial_relation', 'facial_regions'),
])
def test_active_pair_uses_same_mixed_tensor_once_and_transfers_three_nhwc_scales(mode, relation_mode):
    torch.manual_seed(42)
    student, teacher = TinyStudent(), TinyPoster()
    originals = torch.randn(3, 3, 8, 8)
    mixed = 0.65 * originals + 0.35 * originals.flip(0)
    before_student, before_teacher = hook_inventory(student), hook_inventory(teacher)
    output, targets, relation = spatial_kd_forward_pair(
        student, teacher, mixed, mode=mode, student_kwargs={'extra': 'mixed'}
    )
    assert student.calls == teacher.calls == 1
    assert [teacher.ffn1.calls, teacher.ffn2.calls, teacher.ffn3.calls] == [1, 1, 1]
    assert teacher.image_object is mixed and student.image_object is mixed
    assert output['extra'] == 'mixed' and not targets.requires_grad
    expected = torch.stack([
        spatial_relation_kd_per_sample(s, t.permute(0, 3, 1, 2), mode=relation_mode)
        for s, t in zip(student.last_maps, teacher.last_maps)
    ], dim=1).mean(dim=1)
    assert relation.shape == (3,) and relation.dtype == torch.float32
    assert torch.equal(relation, expected)
    assert torch.isfinite(relation).all() and torch.all(relation > 0)
    assert hook_inventory(student) == before_student
    assert hook_inventory(teacher) == before_teacher
    # A later auxiliary flip forward must not overwrite the already captured
    # maps or detach the first forward's relation graph.
    saved = relation.detach().clone()
    student(mixed.flip(-1), return_dict=True)
    assert torch.equal(relation.detach(), saved)
    relation.mean().backward()
    assert all(parameter.grad is None for parameter in teacher.parameters())
    assert any(parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
               for parameter in student.backbone.parameters())
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in student.parameters())


@pytest.mark.parametrize('failure', ['teacher', 'student'])
def test_pair_removes_only_its_own_hooks_when_forward_raises(failure):
    student, teacher = TinyStudent(fail=failure == 'student'), TinyPoster(fail=failure == 'teacher')
    handles = [student.backbone.register_forward_hook(lambda *_args: None),
               teacher.ffn1.register_forward_hook(lambda *_args: None)]
    before_student, before_teacher = hook_inventory(student), hook_inventory(teacher)
    with pytest.raises(RuntimeError, match=f'intentional {failure} failure'):
        spatial_kd_forward_pair(student, teacher, torch.randn(2, 3, 8, 8), mode='global_relation')
    assert hook_inventory(student) == before_student
    assert hook_inventory(teacher) == before_teacher
    for handle in handles:
        handle.remove()


def test_affectnet_wrapper_keeps_project_logits_while_capturing_underlying_poster_ffns():
    native_teacher = TinyPoster(native_logits=True)
    teacher = TeacherLabelPermute(native_teacher, affectnet_to_project_permutation())
    output, targets, relation = spatial_kd_forward_pair(
        TinyStudent(), teacher, torch.randn(2, 3, 8, 8), mode='facial_relation'
    )
    assert torch.equal(targets, torch.tensor([3., 4., 5., 1., 2., 6., 0.]).expand(2, 7))
    assert output['logits'].shape == (2, 7) and relation.shape == (2,)
    assert native_teacher.calls == 1
    assert all(len(module._forward_hooks) == 0 and len(module._forward_pre_hooks) == 0
               for module in teacher.modules())


@pytest.mark.parametrize('epoch,expected', [(0, 0.2), (1, 0.4), (4, 1.0), (20, 1.0)])
def test_registered_weight_uses_five_epoch_warmup(epoch, expected):
    args = SimpleNamespace(spatial_kd_mode='facial_relation', spatial_kd_weight=1.0,
                           spatial_kd_warmup_epochs=5, training_epoch_index=epoch)
    assert spatial_kd_coefficient(args) == expected


def test_default_disabled_and_zero_weight_have_zero_coefficient():
    assert spatial_kd_coefficient(SimpleNamespace()) == 0
    assert spatial_kd_coefficient(SimpleNamespace(spatial_kd_mode='none', spatial_kd_weight=1.0)) == 0
    assert spatial_kd_coefficient(SimpleNamespace(spatial_kd_mode='global_relation', spatial_kd_weight=0)) == 0
    assert spatial_kd_coefficient(SimpleNamespace(spatial_kd_mode='global_relation',
                                                spatial_kd_weight=2.0, spatial_kd_warmup_epochs=0)) == 2


@pytest.mark.parametrize('kwargs', [
    {'spatial_kd_mode': 'unknown'}, {'spatial_kd_weight': -1},
    {'spatial_kd_weight': float('nan')}, {'spatial_kd_warmup_epochs': -1},
])
def test_invalid_weight_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError, match='invalid spatial KD'):
        spatial_kd_coefficient(SimpleNamespace(**kwargs))


def test_gradient_probe_measures_train_graph_without_mutating_weights_or_prior_gradients():
    torch.manual_seed(2026)
    student, teacher = TinyStudent(), TinyPoster()
    output, targets, per_sample = spatial_kd_forward_pair(
        student, teacher, torch.randn(4, 3, 8, 8), mode='global_relation'
    )
    labels = torch.tensor([0, 1, 2, 3])
    base_loss = F.cross_entropy(output['logits'], labels)
    base_loss = base_loss + F.kl_div(
        output['logits'].log_softmax(1), targets.softmax(1), reduction='batchmean'
    )
    parameters = list(student.backbone.parameters())
    for parameter in parameters:
        parameter.grad = torch.randn_like(parameter)
    initial_gradients = [parameter.grad.clone() for parameter in parameters]
    initial_weights = [parameter.detach().clone() for parameter in parameters]
    diagnostic = spatial_gradient_diagnostic(base_loss, per_sample.mean(), parameters)
    scaled_diagnostic = spatial_gradient_diagnostic(
        base_loss, per_sample.mean(), parameters, gradient_scale=128.0
    )
    assert diagnostic['available']
    assert diagnostic['base_gradient_norm'] > 0
    assert diagnostic['relation_gradient_norm'] > 0
    assert -1.000001 <= diagnostic['gradient_cosine'] <= 1.000001
    assert diagnostic['parameters_with_prior_grad'] == len(parameters)
    for key in ('base_gradient_norm', 'relation_gradient_norm',
                'relation_to_base_norm_ratio', 'gradient_cosine'):
        assert scaled_diagnostic[key] == pytest.approx(diagnostic[key], rel=1e-6, abs=1e-8)
    assert all(torch.equal(parameter.grad, initial) for parameter, initial in zip(parameters, initial_gradients))
    assert all(torch.equal(parameter.detach(), initial) for parameter, initial in zip(parameters, initial_weights))
    student.zero_grad(set_to_none=True)
    (base_loss + per_sample.mean()).backward()
    assert any(parameter.grad is not None for parameter in parameters)
    assert all(parameter.grad is None for parameter in teacher.parameters())


def test_gradient_probe_skips_frozen_first_epoch_backbone():
    student, teacher = TinyStudent(), TinyPoster()
    for parameter in student.backbone.parameters():
        parameter.requires_grad_(False)
    output, _, relation = spatial_kd_forward_pair(
        student, teacher, torch.randn(2, 3, 8, 8), mode='global_relation'
    )
    assert not relation.requires_grad
    result = spatial_gradient_diagnostic(output['logits'].sum(), relation.mean(), student.backbone.parameters())
    assert result == {'available': False}


def test_gradient_probe_handles_scaled_half_precision_overflow_without_touching_grad():
    parameter = nn.Parameter(torch.ones(2, dtype=torch.float16))
    parameter.grad = torch.ones_like(parameter)
    previous = parameter.grad.clone()
    base_loss = parameter.float().sum() * 10_000
    relation_loss = parameter.float().square().mean()
    assert torch.isfinite(base_loss) and torch.isfinite(relation_loss)
    result = spatial_gradient_diagnostic(
        base_loss, relation_loss, [parameter], gradient_scale=65_536.0
    )
    assert not result['available'] and result['reason'] == 'nonfinite diagnostic gradient'
    assert torch.equal(parameter.grad, previous)


def test_relations_remain_fp32_inside_cpu_autocast():
    with torch.autocast('cpu', dtype=torch.bfloat16):
        _, _, relation = spatial_kd_forward_pair(
            TinyStudent(), TinyPoster(), torch.randn(2, 3, 8, 8), mode='global_relation'
        )
    assert relation.dtype == torch.float32 and torch.isfinite(relation).all()


@pytest.mark.parametrize('teacher,mode', [(None, 'global_relation'), (GenericTeacher(), 'facial_relation')])
def test_active_mode_rejects_missing_poster_teacher(teacher, mode):
    with pytest.raises(ValueError, match='requires'):
        spatial_kd_forward_pair(TinyStudent(), teacher, torch.randn(2, 3, 8, 8), mode=mode)


def metrics_from_confusion(matrix):
    value = torch.tensor(matrix, dtype=torch.float64)
    recalls = 100 * value.diagonal() / value.sum(1)
    return {
        'accuracy': float(100 * value.diagonal().sum() / value.sum()),
        'mean_class_acc': float(recalls.mean()), 'macro_f1': 90.0,
        'class_acc': recalls.tolist(), 'confusion_matrix': matrix,
    }


def test_default_retention_keeps_mean_guard_but_opt_in_tail_floor_blocks_fear_tradeoff():
    reference_matrix = [[0] * 7 for _ in range(7)]
    for class_id in range(7):
        reference_matrix[class_id][class_id] = 90
        reference_matrix[class_id][(class_id + 1) % 7] = 10
    candidate_matrix = [row.copy() for row in reference_matrix]
    candidate_matrix[1][1] -= 1
    candidate_matrix[1][2] += 1
    candidate_matrix[2][2] += 5
    candidate_matrix[2][3] -= 5
    reference = metrics_from_confusion(reference_matrix)
    candidate = metrics_from_confusion(candidate_matrix)
    default_eligible, default_details = distillation_retention_eligible(candidate, reference)
    assert default_eligible and 'tail_recall_drop:fear' not in default_details['reasons']
    assert distillation_retention_eligible(candidate, reference, tail_recall_max_drop=None)[0]
    strict_eligible, strict_details = distillation_retention_eligible(
        candidate, reference, tail_recall_max_drop=0.0
    )
    assert not strict_eligible and 'tail_recall_drop:fear' in strict_details['reasons']
    assert not strict_details['eligible']
    assert distillation_selection_score(candidate, 'constrained_mca', 85.7, reference) > 0
    assert distillation_selection_score(candidate, 'constrained_mca', 85.7, reference, 0.0) < 0
    assert distillation_retention_eligible(reference, reference, tail_recall_max_drop=0.0)[0]
