"""Training-only spatial attention losses and scoped feature capture.

The facial boxes below are fixed image-relative regions, not landmark-aligned
regions. These are small attention-transfer and spatial-relation baselines,
not reproductions of a facial-region representation method. They add no
inference modules by themselves. Pairwise cosine feature transfer predates
this FER adaptation, e.g. Liu et al., "Structured Knowledge Distillation for
Semantic Segmentation", CVPR 2019:
https://openaccess.thecvf.com/content_CVPR_2019/html/Liu_Structured_Knowledge_Distillation_for_Semantic_Segmentation_CVPR_2019_paper.html

POSTER's FFN shortcuts follow channel LayerNorm. With small learned residual
scales, their mean-square energy may be nearly spatially constant. Inspect that
signal before training; ``source='teacher_pre_norm'`` explicitly captures the
IR convolution outputs instead. Those outputs precede landmark-query fusion.
"""

import math

import torch
import torch.nn.functional as F


FACIAL_REGION_BOXES = (
    ('eyes', (0.0, 0.4, 0.0, 1.0)),
    ('nose', (0.3, 0.7, 0.25, 0.75)),
    ('mouth', (0.55, 0.95, 0.15, 0.85)),
)
RELATION_MAX_SPATIAL_SIZE = 14


def _validate_feature_map(value, name):
    if not isinstance(value, torch.Tensor) or value.ndim != 4:
        raise ValueError(f'{name} must be a tensor with shape [B, C, H, W]')
    if not value.is_floating_point():
        raise ValueError(f'{name} must have a floating-point dtype')
    if any(size == 0 for size in value.shape):
        raise ValueError(f'{name} must have nonempty batch, channel and spatial axes')


def _region_slice(box, height, width):
    h0, h1, w0, w1 = box
    # Floor/ceil retains every pixel intersecting the normalized region. Clamp
    # the upper bounds to at least one pixel even on very small feature maps.
    top = min(math.floor(h0 * height), height - 1)
    bottom = min(max(math.ceil(h1 * height), top + 1), height)
    left = min(math.floor(w0 * width), width - 1)
    right = min(max(math.ceil(w1 * width), left + 1), width)
    return slice(top, bottom), slice(left, right)


def region_attention_kd_per_sample(student_maps, teacher_maps, mode='global'):
    """Return normalized spatial-energy distances with shape [B], in float32.

    Each input is one NCHW feature tensor. Channels may differ; batch size and
    device must match. The teacher is detached and resized with bilinear
    interpolation to the student's spatial size before its energy is computed.
    Multiple scales can be averaged by the caller, with separate calls here.

    Energy is ``mean_channels(feature**2)``. Within each region its flattened
    vector is L2 normalized, followed by a sum of squared differences. The
    ``facial_regions`` result averages the eyes, nose and mouth distances.
    The ``global`` result uses the entire map. Zero-energy maps stay finite.
    This uses a spatial sum, so its weight is not interchangeable with the
    spatial-mean loss in the original attention-transfer implementation.
    """
    if mode not in ('global', 'facial_regions'):
        raise ValueError("mode must be 'global' or 'facial_regions'")
    _validate_feature_map(student_maps, 'student_maps')
    _validate_feature_map(teacher_maps, 'teacher_maps')
    if student_maps.shape[0] != teacher_maps.shape[0]:
        raise ValueError('student and teacher maps must have the same batch size')
    if student_maps.device != teacher_maps.device:
        raise ValueError('student and teacher maps must be on the same device')

    student = student_maps.float()
    teacher = teacher_maps.detach().float()
    height, width = student.shape[-2:]
    if teacher.shape[-2:] != (height, width):
        teacher = F.interpolate(
            teacher, size=(height, width), mode='bilinear', align_corners=False
        )
    student_energy = student.square().mean(dim=1)
    teacher_energy = teacher.square().mean(dim=1)
    boxes = ((0.0, 1.0, 0.0, 1.0),) if mode == 'global' else (
        box for _, box in FACIAL_REGION_BOXES
    )
    losses = []
    for box in boxes:
        rows, columns = _region_slice(box, height, width)
        student_vector = F.normalize(
            student_energy[:, rows, columns].flatten(1), p=2, dim=1, eps=1e-12
        )
        teacher_vector = F.normalize(
            teacher_energy[:, rows, columns].flatten(1), p=2, dim=1, eps=1e-12
        )
        losses.append((student_vector - teacher_vector).square().sum(dim=1))
    return torch.stack(losses, dim=1).mean(dim=1)


def _off_diagonal_relation_loss(student_region, teacher_region):
    height, width = student_region.shape[-2:]
    pooled_size = (
        min(height, RELATION_MAX_SPATIAL_SIZE),
        min(width, RELATION_MAX_SPATIAL_SIZE),
    )
    if pooled_size != (height, width):
        student_region = F.adaptive_avg_pool2d(student_region, pooled_size)
        teacher_region = F.adaptive_avg_pool2d(teacher_region, pooled_size)
    token_count = pooled_size[0] * pooled_size[1]
    if token_count <= 1:
        # There is no pair to compare. Keep a finite zero student gradient.
        return student_region.flatten(1).sum(dim=1) * 0.0
    student_tokens = F.normalize(
        student_region.flatten(2), p=2, dim=1, eps=1e-12
    )
    teacher_tokens = F.normalize(
        teacher_region.flatten(2), p=2, dim=1, eps=1e-12
    )
    student_gram = torch.bmm(student_tokens.transpose(1, 2), student_tokens)
    teacher_gram = torch.bmm(teacher_tokens.transpose(1, 2), teacher_tokens)
    diagonal = torch.eye(
        token_count, dtype=torch.bool, device=student_region.device
    ).unsqueeze(0)
    squared_difference = (student_gram - teacher_gram).square().masked_fill(
        diagonal, 0.0
    )
    return squared_difference.sum(dim=(1, 2)) / (token_count * (token_count - 1))


def spatial_relation_kd_per_sample(student_maps, teacher_maps, mode='global'):
    """Return cosine spatial-relation errors with shape [B], in float32.

    Teacher maps are detached and bilinearly resized to the student's spatial
    size. Channels may differ. For each fixed region, both feature tensors are
    adaptively average pooled, if necessary, to at most 14 by 14 tokens. After
    pooling, every token is L2 normalized over channels. The loss is the mean
    squared difference of teacher and student cosine Gram entries, excluding
    self-pairs on the diagonal, averaged equally over regions. A one-token
    region contributes exactly zero. Zero feature vectors also remain finite.

    ``global`` uses one whole-image region; ``facial_regions`` uses the same
    three image-relative boxes as attention KD, not actual landmark alignment.
    Channel rotation and positive scalar feature scaling do not change the
    relation. This can retain directional structure in LayerNorm features even
    when their energy maps are nearly constant; useful semantic transfer and
    long-tail gains still require experiments. It is a FER adaptation of
    established spatial pairwise distillation, not a new relational theory.
    """
    if mode not in ('global', 'facial_regions'):
        raise ValueError("mode must be 'global' or 'facial_regions'")
    _validate_feature_map(student_maps, 'student_maps')
    _validate_feature_map(teacher_maps, 'teacher_maps')
    if student_maps.shape[0] != teacher_maps.shape[0]:
        raise ValueError('student and teacher maps must have the same batch size')
    if student_maps.device != teacher_maps.device:
        raise ValueError('student and teacher maps must be on the same device')
    # bmm is autocast eligible: disable autocast explicitly so cosine relations
    # are actually computed in float32, including when called under AMP.
    with torch.autocast(device_type=student_maps.device.type, enabled=False):
        student = student_maps.float()
        teacher = teacher_maps.detach().float()
        height, width = student.shape[-2:]
        if teacher.shape[-2:] != (height, width):
            teacher = F.interpolate(
                teacher, size=(height, width), mode='bilinear', align_corners=False
            )
        boxes = ((0.0, 1.0, 0.0, 1.0),) if mode == 'global' else (
            box for _, box in FACIAL_REGION_BOXES
        )
        losses = []
        for box in boxes:
            rows, columns = _region_slice(box, height, width)
            losses.append(_off_diagonal_relation_loss(
                student[:, :, rows, columns], teacher[:, :, rows, columns]
            ))
        return torch.stack(losses, dim=1).mean(dim=1)


class RegionFeatureHookCollector:
    """Capture three feature maps during forward inside a context manager.

    ``source='teacher'`` captures POSTER ``ffn1/2/3`` outputs as NHWC and returns
    detached NCHW maps. ``source='teacher_pre_norm'`` captures ``conv1/2/3`` as
    NCHW, before LayerNorm and landmark-query fusion. For explicit alternatives,
    set three ``capture_modules`` names and ``capture_layout='NHWC'|'NCHW'``.
    ``source='student'`` captures the NCHW tuple/list returned by ``backbone``
    and preserves its gradient graph. No model forward method is changed.

    Read ``collector.maps`` after forward and before leaving ``with``. A new
    model forward clears previous captures. Context exit removes only this
    collector's hooks and releases its tensor references, including on errors.
    The collector does not change train/eval modes or disable teacher forward
    autograd; callers normally run the teacher with ``torch.no_grad()``.
    Concurrent forwards through the same collector are unsupported.
    """

    def __init__(self, model, source='teacher', capture_modules=None,
                 capture_layout=None):
        if source not in ('teacher', 'teacher_pre_norm', 'student'):
            raise ValueError('source must be teacher, teacher_pre_norm or student')
        if source == 'student':
            if capture_modules is not None:
                raise ValueError('student capture uses the backbone tuple/list')
            if capture_layout not in (None, 'NCHW'):
                raise ValueError('student backbone maps must use NCHW layout')
            names, layout = ('backbone',), 'NCHW'
        elif capture_modules is None:
            names = ('ffn1', 'ffn2', 'ffn3') if source == 'teacher' else (
                'conv1', 'conv2', 'conv3'
            )
            layout = capture_layout or ('NHWC' if source == 'teacher' else 'NCHW')
        else:
            if isinstance(capture_modules, str) or len(capture_modules) != 3:
                raise ValueError('teacher capture_modules must contain three names')
            if capture_layout is None:
                raise ValueError('custom teacher modules require an explicit layout')
            names, layout = tuple(capture_modules), capture_layout
        if layout not in ('NHWC', 'NCHW'):
            raise ValueError('capture_layout must be NHWC or NCHW')
        if len(set(names)) != len(names) or not all(
                isinstance(name, str) and name for name in names):
            raise ValueError('capture module names must be distinct nonempty strings')
        self.model = model
        self.source = source
        self.capture_modules = names
        self.capture_layout = layout
        self._handles = []
        self._maps = {}
        self._active = False

    @property
    def maps(self):
        if set(self._maps) != {0, 1, 2}:
            raise RuntimeError('three maps have not been captured in the current forward')
        return tuple(self._maps[index] for index in range(3))

    def clear(self):
        self._maps.clear()

    def _begin_forward(self, module, inputs):
        self.clear()

    def _capture_teacher(self, index, output):
        _validate_feature_map(output, 'teacher hook output')
        value = output.detach()
        if self.capture_layout == 'NHWC':
            value = value.permute(0, 3, 1, 2)
        self._maps[index] = value

    def _teacher_hook(self, index):
        def hook(module, inputs, output):
            self._capture_teacher(index, output)
        return hook

    def _student_hook(self, module, inputs, output):
        if not isinstance(output, (tuple, list)) or len(output) != 3:
            raise ValueError('student backbone must return a tuple/list of three maps')
        for index, value in enumerate(output):
            _validate_feature_map(value, 'student backbone output')
        self._maps = dict(enumerate(output))

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.clear()
        self._active = False

    def __enter__(self):
        if self._active:
            raise RuntimeError('this collector is already active')
        modules = dict(self.model.named_modules())
        missing = [name for name in self.capture_modules if name not in modules]
        if missing:
            raise ValueError(f'capture modules not found: {missing}')
        self.clear()
        try:
            self._handles.append(self.model.register_forward_pre_hook(self._begin_forward))
            if self.source == 'student':
                self._handles.append(modules['backbone'].register_forward_hook(
                    self._student_hook
                ))
            else:
                for index, name in enumerate(self.capture_modules):
                    self._handles.append(modules[name].register_forward_hook(
                        self._teacher_hook(index)
                    ))
            self._active = True
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
