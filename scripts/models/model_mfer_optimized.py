"""Multi-scale facial-expression recognition models."""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    MobileNet_V3_Large_Weights,
    MobileNet_V3_Small_Weights,
    mobilenet_v3_large,
    mobilenet_v3_small,
)
from .offline_weights import starnet_pretrained_overlay


FP32_EDGE_BUDGET_BYTES = 5 * 1024 * 1024
MOBILENET_MAX_PARAMETERS = 4_000_000
TIMM_MFER_MODELS = {
    'timm_efficientformerv2_s0':
        'efficientformerv2_s0.snap_dist_in1k',
    'timm_fastvit_t8': 'fastvit_t8.apple_dist_in1k',
    'timm_mobilenetv4_conv_small':
        'mobilenetv4_conv_small.e2400_r224_in1k',
    'timm_starnet_s1': 'starnet_s1.in1k',
    'timm_starnet_s2': 'starnet_s2.in1k',
    'timm_starnet_s3': 'starnet_s3.in1k',
}


class DSAttentionOptimized(nn.Module):
    """Dynamic-static spatial attention with a bounded residual gate."""

    def __init__(self, channels, kernel_size=3, reduction=8,
                 residual_scale=0.01):
        super().__init__()
        self.local_conv = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )

        hidden_dim = max(channels // reduction, 8)
        self.global_transform = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels, 1, bias=False),
        )
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, x):
        batch, channels, height, width = x.shape
        local_query = self.local_conv(x)
        global_key = self.global_transform(x)
        dynamic_key = global_key * x

        attention = F.softmax(
            (dynamic_key + local_query).reshape(batch, channels, -1),
            dim=-1,
        )
        # Keep a spatial mean of one so attention does not shrink activations.
        attention = attention.reshape(batch, channels, height, width)
        attention = attention * (height * width)

        attended = attention * self.value(x)
        gate = torch.tanh(self.residual_scale)
        return x + gate * attended


class CoordinateAttention(nn.Module):
    """Coordinate Attention with separate height and width encoding."""

    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.Hardswish(),
        )
        self.height_gate = nn.Conv2d(hidden, channels, 1)
        self.width_gate = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        height, width = x.shape[-2:]
        height_context = x.mean(dim=3, keepdim=True)
        width_context = x.mean(dim=2, keepdim=True).transpose(2, 3)
        context = torch.cat([height_context, width_context], dim=2)
        context = self.reduce(context)
        height_context, width_context = torch.split(
            context, [height, width], dim=2
        )
        height_gate = self.height_gate(height_context).sigmoid()
        width_gate = self.width_gate(
            width_context.transpose(2, 3)
        ).sigmoid()
        return x * height_gate * width_gate


class EfficientChannelAttention(nn.Module):
    """ECA-Net channel interaction without a dimensionality reduction."""

    def __init__(self, channels, gamma=2, bias=1):
        super().__init__()
        kernel = int(abs((math.log2(channels) + bias) / gamma))
        kernel = kernel if kernel % 2 else kernel + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel, padding=kernel // 2, bias=False
        )

    def forward(self, x):
        weights = self.pool(x).flatten(2).transpose(1, 2)
        weights = self.conv(weights).transpose(1, 2).unsqueeze(-1)
        return x * weights.sigmoid()


class SimAM(nn.Module):
    """Parameter-free energy-based attention from SimAM."""

    def __init__(self, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        spatial_count = max(x.shape[-2] * x.shape[-1] - 1, 1)
        deviation = (x - x.mean(dim=(2, 3), keepdim=True)).square()
        variance = deviation.sum(dim=(2, 3), keepdim=True) / spatial_count
        energy = deviation / (4.0 * (variance + self.epsilon)) + 0.5
        return x * energy.sigmoid()


class HaarWaveletTransform(nn.Module):
    """Fixed orthonormal Haar DWT/IWT with odd-size padding support."""

    def __init__(self, channels):
        super().__init__()
        filters = torch.tensor([
            [[1.0, 1.0], [1.0, 1.0]],
            [[-1.0, -1.0], [1.0, 1.0]],
            [[-1.0, 1.0], [-1.0, 1.0]],
            [[1.0, -1.0], [-1.0, 1.0]],
        ]).unsqueeze(1) * 0.5
        self.channels = channels
        self.register_buffer(
            'filters', filters.repeat(channels, 1, 1, 1),
            persistent=True,
        )

    def dwt(self, x):
        height, width = x.shape[-2:]
        pad_height = height % 2
        pad_width = width % 2
        if pad_height or pad_width:
            x = F.pad(x, (0, pad_width, 0, pad_height))
        coefficients = F.conv2d(
            x, self.filters, stride=2, groups=self.channels
        )
        return coefficients, (height, width)

    def iwt(self, coefficients, output_size):
        restored = F.conv_transpose2d(
            coefficients, self.filters, stride=2, groups=self.channels
        )
        height, width = output_size
        return restored[..., :height, :width]

    def forward(self, x):
        coefficients, output_size = self.dwt(x)
        return self.iwt(coefficients, output_size)


class MRFFILite(nn.Module):
    """Mamba-free multi-receptive adapter inspired by MobileMamba MRFFI."""

    def __init__(self, channels, kernel_size, mode='wavelet'):
        super().__init__()
        if mode not in {'local', 'wavelet'}:
            raise ValueError('MRFFILite mode must be local or wavelet')
        if channels % 4 != 0:
            raise ValueError('MRFFILite channels must be divisible by four')
        self.channels = channels
        self.kernel_size = kernel_size
        self.mode = mode
        self.wavelet_channels = channels // 4
        self.local_channels = channels // 4
        self.identity_channels = channels // 2

        if mode == 'wavelet':
            self.wavelet = HaarWaveletTransform(self.wavelet_channels)
            transformed_channels = self.wavelet_channels * 4
            self.wavelet_conv = nn.Sequential(
                nn.Conv2d(
                    transformed_channels,
                    transformed_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                    groups=transformed_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(transformed_channels),
                nn.SiLU(),
            )
        else:
            self.wavelet = None
            self.wavelet_conv = None

        self.local_conv = nn.Sequential(
            nn.Conv2d(
                self.local_channels,
                self.local_channels,
                kernel_size,
                padding=kernel_size // 2,
                groups=self.local_channels,
                bias=False,
            ),
            nn.BatchNorm2d(self.local_channels),
            nn.SiLU(),
        )
        self.projection = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, x):
        wavelet_part, local_part, identity_part = torch.split(
            x,
            [self.wavelet_channels, self.local_channels,
             self.identity_channels],
            dim=1,
        )
        if self.wavelet is not None:
            coefficients, output_size = self.wavelet.dwt(wavelet_part)
            coefficients = self.wavelet_conv(coefficients)
            wavelet_part = self.wavelet.iwt(coefficients, output_size)
        local_part = self.local_conv(local_part)
        fused = torch.cat(
            [wavelet_part, local_part, identity_part], dim=1
        )
        return x + self.projection(fused)


class MultiscaleClassifierOptimized(nn.Module):
    """Fuse pooled features from three actual backbone resolutions."""

    def __init__(self, in_channels, num_classes, dropout=0.3,
                 projection_dim=None, dynamic_scale_fusion=False,
                 expert_mode='none', expert_tau_list=(0.0, 0.5, 1.0)):
        super().__init__()
        if len(in_channels) < 2:
            raise ValueError("multiscale classifier requires at least two stages")

        self.in_channels = tuple(in_channels)
        self.num_scales = len(self.in_channels)
        self.projection_dim = projection_dim or max(64, self.in_channels[-1] // 2)
        self.feature_dim = self.projection_dim * self.num_scales
        self.dynamic_scale_fusion = dynamic_scale_fusion
        if expert_mode not in {'none', 'balpoe'}:
            raise ValueError("expert_mode must be 'none' or 'balpoe'")
        self.expert_mode = expert_mode
        self.expert_tau_list = tuple(float(value) for value in expert_tau_list)
        if expert_mode == 'balpoe' and not self.expert_tau_list:
            raise ValueError('BalPoE requires at least one expert tau')

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.projections = nn.ModuleList()
        self.classifiers = nn.ModuleList()
        for channels in self.in_channels:
            self.projections.append(
                nn.Sequential(
                    nn.Linear(channels * 2, self.projection_dim),
                    nn.LayerNorm(self.projection_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )
            self.classifiers.append(
                nn.Linear(self.projection_dim, num_classes)
            )

        self.fusion_head = nn.Sequential(
            nn.Linear(self.feature_dim, self.projection_dim),
            nn.LayerNorm(self.projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.projection_dim, num_classes),
        )
        # Keep the legacy state dict untouched when expert_mode is disabled.
        # BalPoE experts start from the same fusion-head initialization so the
        # first forward is a conservative ensemble rather than three random
        # classifiers.
        self.expert_heads = nn.ModuleList()
        if self.expert_mode == 'balpoe':
            self.expert_heads = nn.ModuleList(
                copy.deepcopy(self.fusion_head)
                for _ in self.expert_tau_list
            )
        self.fusion_weights = nn.Parameter(torch.zeros(self.num_scales))
        self.scale_gate = (
            nn.Linear(self.feature_dim, self.num_scales)
            if dynamic_scale_fusion else None
        )
        self.branch_mix_logit = nn.Parameter(torch.tensor(0.0))

    def _dual_pool(self, feature_map):
        avg_features = torch.flatten(self.avgpool(feature_map), 1)
        max_features = torch.flatten(self.maxpool(feature_map), 1)
        return torch.cat([avg_features, max_features], dim=1)

    def forward(self, feature_maps, return_experts=False):
        if len(feature_maps) != self.num_scales:
            raise ValueError(
                f"expected {self.num_scales} feature maps, got {len(feature_maps)}"
            )

        projected = []
        scale_logits = []
        for feature_map, projection, classifier in zip(
                feature_maps, self.projections, self.classifiers):
            scale_features = projection(self._dual_pool(feature_map))
            projected.append(scale_features)
            scale_logits.append(classifier(scale_features))

        fused_features = torch.cat(projected, dim=1)
        fusion_logits = self.fusion_head(fused_features)
        expert_logits = []
        if self.expert_heads:
            expert_logits = [head(fused_features) for head in self.expert_heads]
            # The expert average replaces only the fusion branch. Scale
            # branches and their learned mixture remain unchanged.
            fusion_logits = torch.stack(expert_logits, dim=1).mean(dim=1)
        if self.scale_gate is None:
            branch_weights = F.softmax(self.fusion_weights, dim=0)
            branch_logits = sum(
                weight * logits
                for weight, logits in zip(branch_weights, scale_logits)
            )
        else:
            branch_weights = F.softmax(
                self.scale_gate(fused_features) + self.fusion_weights, dim=1
            )
            stacked_logits = torch.stack(scale_logits, dim=1)
            branch_logits = (
                branch_weights.unsqueeze(-1) * stacked_logits
            ).sum(dim=1)
        branch_mix = torch.sigmoid(self.branch_mix_logit)
        output = (1.0 - branch_mix) * fusion_logits + branch_mix * branch_logits
        if return_experts:
            return output, scale_logits, fused_features, expert_logits
        return output, scale_logits, fused_features

    def class_attention_map(self, feature_map, scale_index=-1):
        """Build tied class maps from an MSC branch without new parameters."""
        channels = self.in_channels[scale_index]
        projection = self.projections[scale_index]
        linear = projection[0]
        classifier = self.classifiers[scale_index]
        weight = linear.weight[:, :channels] + linear.weight[:, channels:]
        spatial = F.conv2d(
            feature_map,
            weight.unsqueeze(-1).unsqueeze(-1),
            bias=linear.bias,
        )
        spatial = spatial.permute(0, 2, 3, 1)
        spatial = projection[2](projection[1](spatial))
        spatial = F.linear(spatial, classifier.weight, classifier.bias)
        return spatial.permute(0, 3, 1, 2)


class Stage3GAPClassifier(nn.Module):
    """Single-scale Stage-3 GAP head used by the true no-MSC ablation."""

    def __init__(self, in_channels, num_classes, dropout=0.3):
        super().__init__()
        self.feature_dim = int(in_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(self.feature_dim, num_classes)

    def forward(self, feature_maps, return_experts=False):
        if len(feature_maps) != 3:
            raise ValueError(
                f"expected three feature maps, got {len(feature_maps)}"
            )
        features = torch.flatten(self.pool(feature_maps[-1]), 1)
        logits = self.linear(self.dropout(features))
        if return_experts:
            return logits, [], features, []
        return logits, [], features


class StochasticDepth(nn.Module):
    """Per-sample stochastic depth."""

    def __init__(self, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x

        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class MFERBlock(nn.Module):
    """Depthwise-separable residual block with optional DS attention."""

    def __init__(self, in_channels, out_channels, stride=1,
                 dropout=0.1, drop_path=0.1, use_ds_attention=True):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                3,
                stride,
                1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.attention = (
            DSAttentionOptimized(out_channels)
            if use_ds_attention else nn.Identity()
        )
        self.drop_path = (
            StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.attention(out)
        out = self.drop_path(out)
        return out + identity


class MFERTransitionBlock(nn.Module):
    """Change stage width/resolution without repeating attention."""

    def __init__(self, in_channels, out_channels, stride=1, drop_path=0.0):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                3,
                stride,
                1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.drop_path = (
            StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()
        )

    def forward(self, x):
        return self.shortcut(x) + self.drop_path(self.main(x))


class MFERExpandedBlock(nn.Module):
    """Expand channels inside a residual block to add semantic capacity."""

    def __init__(self, channels, expansion_ratio=4, drop_path=0.0,
                 layer_scale_init=1e-6):
        super().__init__()
        hidden_channels = channels * expansion_ratio
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.channel_mixing = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.layer_scale = nn.Parameter(
            torch.full((1, channels, 1, 1), float(layer_scale_init))
        )
        self.drop_path = (
            StochasticDepth(drop_path) if drop_path > 0 else nn.Identity()
        )

    def forward(self, x):
        residual = self.depthwise(x)
        residual = self.channel_mixing(residual)
        return x + self.drop_path(self.layer_scale * residual)


class MFEROptimized(nn.Module):
    """MFER model with compact baselines and deeper capacity variants."""

    MODEL_CONFIGS = {
        'tiny': {
            'channels': [24, 48, 96, 192, 256],
        },
        'edge_5mb': {
            'channels': [32, 64, 128, 240, 352],
            'fallback_channels': [32, 64, 128, 224, 320],
        },
        'small': {
            'channels': [32, 64, 128, 256, 384],
        },
        'base': {
            'channels': [48, 96, 192, 384, 512],
        },
        'deep_s': {
            'channels': [48, 96, 192, 384, 512],
            'depths': [2, 2, 6, 2],
            'expansion_ratio': 4,
            'attention_stages': [2, 3, 4],
        },
        'deep_b': {
            'channels': [48, 96, 192, 384, 512],
            'depths': [2, 2, 8, 3],
            'expansion_ratio': 4,
            'attention_stages': [2, 3, 4],
        },
        'deep_l': {
            'channels': [48, 96, 192, 384, 512],
            'depths': [3, 3, 12, 4],
            'expansion_ratio': 4,
            'attention_stages': [2, 3, 4],
        },
    }

    def __init__(self, num_classes=7, model_size='tiny',
                 dropout=0.4, drop_path_rate=0.3,
                 use_ds_attention=True, use_msc=True):
        super().__init__()
        if model_size not in self.MODEL_CONFIGS:
            raise ValueError(
                f"model_size must be one of: {list(self.MODEL_CONFIGS)}"
            )

        self.model_size = model_size
        self.use_msc = use_msc
        self.use_ds_attention = use_ds_attention
        config = self.MODEL_CONFIGS[model_size]
        channels = list(config['channels'])
        if model_size == 'edge_5mb':
            estimated_bytes = self._estimated_model_bytes(
                channels, use_ds_attention, use_msc, num_classes
            )
            if estimated_bytes > FP32_EDGE_BUDGET_BYTES:
                channels = list(config['fallback_channels'])
        self.channels = channels
        self.depths = list(config.get('depths', [1, 1, 1, 1]))
        self.is_deep_variant = 'depths' in config
        self.expansion_ratio = int(config.get('expansion_ratio', 1))
        self.attention_stages = tuple(
            config.get('attention_stages', [1, 2, 3, 4, 'final'])
            if use_ds_attention else []
        )

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.GELU(),
        )

        if self.is_deep_variant:
            self._build_deep_backbone(config, drop_path_rate)
        else:
            self._build_compact_backbone(
                dropout, drop_path_rate, use_ds_attention
            )

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        if use_msc:
            self.classifier = MultiscaleClassifierOptimized(
                [channels[2], channels[3], channels[4]],
                num_classes,
                dropout=dropout,
            )
            self.feature_dim = self.classifier.feature_dim
        else:
            pooled_dim = channels[4] * 2
            hidden_dim = pooled_dim // 2
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(pooled_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim, num_classes),
            )
            self.feature_dim = pooled_dim

        self._initialize_weights()
        if self.model_size == 'edge_5mb':
            self._enforce_edge_budget()
        self._print_model_info()

    def _build_compact_backbone(self, dropout, drop_path_rate,
                                use_ds_attention):
        channels = self.channels
        drop_path_rates = torch.linspace(0, drop_path_rate, 4).tolist()
        self.layer1 = MFERBlock(
            channels[0], channels[1], 1,
            dropout * 0.5, drop_path_rates[0], use_ds_attention,
        )
        self.layer2 = MFERBlock(
            channels[1], channels[2], 2,
            dropout * 0.6, drop_path_rates[1], use_ds_attention,
        )
        self.layer3 = MFERBlock(
            channels[2], channels[3], 2,
            dropout * 0.7, drop_path_rates[2], use_ds_attention,
        )
        self.layer4 = MFERBlock(
            channels[3], channels[4], 2,
            dropout * 0.8, drop_path_rates[3], use_ds_attention,
        )
        self.stage_attentions = nn.ModuleList()
        self.final_attention = (
            DSAttentionOptimized(channels[4])
            if use_ds_attention else nn.Identity()
        )

    def _build_deep_backbone(self, config, drop_path_rate):
        channels = self.channels
        total_blocks = sum(self.depths)
        drop_path_rates = torch.linspace(
            0, drop_path_rate, total_blocks
        ).tolist()
        rate_offset = 0
        stages = []
        for stage_index, depth in enumerate(self.depths):
            in_channels = channels[stage_index]
            out_channels = channels[stage_index + 1]
            stride = 1 if stage_index == 0 else 2
            stage_rates = drop_path_rates[rate_offset:rate_offset + depth]
            rate_offset += depth
            blocks = [
                MFERTransitionBlock(
                    in_channels,
                    out_channels,
                    stride=stride,
                    drop_path=stage_rates[0],
                )
            ]
            blocks.extend(
                MFERExpandedBlock(
                    out_channels,
                    expansion_ratio=self.expansion_ratio,
                    drop_path=stage_rates[block_index],
                )
                for block_index in range(1, depth)
            )
            stages.append(nn.Sequential(*blocks))

        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        attention_stage_ids = set(config['attention_stages'])
        self.stage_attentions = nn.ModuleList([
            DSAttentionOptimized(stage_channels)
            if self.use_ds_attention and stage_id in attention_stage_ids
            else nn.Identity()
            for stage_id, stage_channels in enumerate(channels[1:], start=1)
        ])
        # Stage4 attention is already in stage_attentions; do not duplicate it.
        self.final_attention = nn.Identity()

    @staticmethod
    def _attention_params(channels):
        hidden = max(channels // 8, 8)
        return (
            channels * 3 * 3
            + 2 * channels
            + channels * hidden
            + hidden * channels
            + channels * channels
            + 1
        )

    @classmethod
    def _estimated_model_bytes(cls, channels, use_ds_attention=True,
                               use_msc=True, num_classes=7):
        c0, c1, c2, c3, c4 = channels
        params = 3 * c0 * 3 * 3 + 2 * c0
        for in_ch, out_ch in ((c0, c1), (c1, c2), (c2, c3), (c3, c4)):
            params += in_ch * 3 * 3 + 2 * in_ch
            params += in_ch * out_ch + 2 * out_ch
            params += in_ch * out_ch + 2 * out_ch
            if use_ds_attention:
                params += cls._attention_params(out_ch)
        if use_ds_attention:
            params += cls._attention_params(c4)

        if use_msc:
            projection_dim = max(64, c4 // 2)
            for stage_channels in (c2, c3, c4):
                params += 2 * stage_channels * projection_dim
                params += projection_dim + 2 * projection_dim
                params += projection_dim * num_classes + num_classes
            feature_dim = projection_dim * 3
            params += feature_dim * projection_dim + projection_dim
            params += 2 * projection_dim
            params += projection_dim * num_classes + num_classes
            params += 4
        else:
            pooled_dim = c4 * 2
            hidden_dim = pooled_dim // 2
            params += pooled_dim * hidden_dim + hidden_dim
            params += 2 * hidden_dim
            params += hidden_dim * num_classes + num_classes
        return params * 4

    def _edge_size_bytes(self):
        param_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.parameters()
        )
        buffer_bytes = sum(
            buffer.numel() * buffer.element_size()
            for buffer in self.buffers()
        )
        return param_bytes + buffer_bytes

    def _enforce_edge_budget(self):
        size_bytes = self._edge_size_bytes()
        if size_bytes > FP32_EDGE_BUDGET_BYTES:
            raise ValueError(
                "MFER edge_5mb exceeds the 5MB FP32 budget "
                f"({size_bytes / 1024 / 1024:.2f}MB)"
            )

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode='fan_out', nonlinearity='relu'
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def _print_model_info(self):
        total_params = sum(parameter.numel() for parameter in self.parameters())
        print(f"\n{'=' * 70}")
        print(f"MFER-{self.model_size.upper()}")
        print(f"{'=' * 70}")
        print(f"channels: {self.channels}")
        print(f"depths: {self.depths}")
        if self.is_deep_variant:
            print(f"channel expansion: {self.expansion_ratio}x")
        print(f"parameters: {total_params / 1e6:.2f}M")
        print(f"feature dimension: {self.feature_dim}")
        if self.model_size == 'edge_5mb':
            print(
                f"FP32 parameters and buffers: "
                f"{self._edge_size_bytes() / 1024 / 1024:.2f}MB"
            )
        print(f"DS attention stages: {self.attention_stages or 'disabled'}")
        print("pretrained backbone: none (random initialization)")
        print(f"true multi-scale classifier: {self.use_msc}")
        print(f"{'=' * 70}\n")

    def _dual_pool(self, feature_map):
        avg_features = torch.flatten(self.avgpool(feature_map), 1)
        max_features = torch.flatten(self.maxpool(feature_map), 1)
        return torch.cat([avg_features, max_features], dim=1)

    def forward(self, x, return_features=False, return_dict=False):
        x = self.stem(x)
        stage1 = self.layer1(x)
        if self.is_deep_variant:
            stage1 = self.stage_attentions[0](stage1)
            stage2 = self.stage_attentions[1](self.layer2(stage1))
            stage3 = self.stage_attentions[2](self.layer3(stage2))
            stage4 = self.stage_attentions[3](self.layer4(stage3))
        else:
            stage2 = self.layer2(stage1)
            stage3 = self.layer3(stage2)
            stage4 = self.final_attention(self.layer4(stage3))

        if self.use_msc:
            output, scale_outputs, features = self.classifier(
                [stage2, stage3, stage4]
            )
        else:
            features = self._dual_pool(stage4)
            output = self.classifier(features)
            scale_outputs = []

        if return_dict:
            return {
                'logits': output,
                'features': features,
                'scale_logits': scale_outputs,
            }
        if return_features:
            return output, features
        if self.use_msc:
            return output, scale_outputs
        return output


class _MobileNetV3SmallBase(nn.Module):
    """Shared pretrained MobileNetV3-Small feature extractor."""

    channels = [24, 40, 576]
    depths = []
    expansion_ratio = 1
    pretrained_weights_name = 'MobileNet_V3_Small_Weights.DEFAULT'

    def __init__(self, pretrained_backbone='imagenet',
                 max_model_parameters=MOBILENET_MAX_PARAMETERS):
        super().__init__()
        if pretrained_backbone not in {'imagenet', 'none'}:
            raise ValueError(
                "pretrained_backbone must be one of: imagenet, none"
            )
        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained_backbone == 'imagenet' else None
        )
        try:
            source_model = mobilenet_v3_small(weights=weights)
        except Exception as exc:
            if pretrained_backbone == 'imagenet':
                raise RuntimeError(
                    "failed to load MobileNetV3-Small ImageNet weights; "
                    "download/cache the official torchvision weights or "
                    "explicitly use pretrained_backbone='none'"
                ) from exc
            raise
        self.backbone = source_model.features
        self.source_classifier = source_model.classifier
        self.pretrained_backbone = pretrained_backbone
        self.max_model_parameters = int(max_model_parameters)
        self._backbone_frozen = False

    def backbone_parameters(self):
        return self.backbone.parameters()

    def set_backbone_trainable(self, trainable):
        self._backbone_frozen = not trainable
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(trainable)
        if self._backbone_frozen:
            self._freeze_backbone_batch_norm()

    def _freeze_backbone_batch_norm(self):
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def train(self, mode=True):
        super().train(mode)
        if mode and self._backbone_frozen:
            self._freeze_backbone_batch_norm()
        return self

    def _enforce_parameter_budget(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        if total > self.max_model_parameters:
            raise ValueError(
                f"MobileNetV3 model has {total:,} parameters, exceeding "
                f"the configured limit of {self.max_model_parameters:,}"
            )

    def _forward_backbone(self, x, collect_multiscale=False):
        feature_maps = []
        capture_indices = {3, 6, 12}
        for index, block in enumerate(self.backbone):
            x = block(x)
            if collect_multiscale and index in capture_indices:
                feature_maps.append(x)
        if collect_multiscale:
            if len(feature_maps) != 3:
                raise RuntimeError(
                    "unexpected torchvision MobileNetV3-Small feature layout"
                )
            return feature_maps
        return x


class MobileNetV3SmallBaseline(_MobileNetV3SmallBase):
    """Official MobileNetV3-Small head adapted from 1000 to FER classes."""

    def __init__(self, num_classes=7, dropout=0.2,
                 pretrained_backbone='imagenet',
                 max_model_parameters=MOBILENET_MAX_PARAMETERS, **_kwargs):
        super().__init__(pretrained_backbone, max_model_parameters)
        self.model_size = 'mobilenet_v3_small_baseline'
        self.use_msc = False
        self.use_ds_attention = False
        self.feature_dim = 1024
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = self.source_classifier
        del self.source_classifier
        self.classifier[2].p = dropout
        self.classifier[3] = nn.Linear(1024, num_classes)
        self._enforce_parameter_budget()

    def forward(self, x, return_features=False, return_dict=False):
        x = self._forward_backbone(x)
        x = torch.flatten(self.avgpool(x), 1)
        features = self.classifier[:3](x)
        logits = self.classifier[3](features)
        if return_dict:
            return {
                'logits': logits,
                'features': features,
                'scale_logits': [],
            }
        if return_features:
            return logits, features
        return logits


class MobileNetV3SmallMFER(_MobileNetV3SmallBase):
    """MobileNetV3-Small with MFER attention and multi-scale fusion."""

    def __init__(self, num_classes=7, dropout=0.4,
                 use_ds_attention=True, use_msc=True,
                 pretrained_backbone='imagenet', projection_dim=256,
                 max_model_parameters=MOBILENET_MAX_PARAMETERS, **_kwargs):
        super().__init__(pretrained_backbone, max_model_parameters)
        self.model_size = 'mobilenet_v3_small_mfer'
        del self.source_classifier
        self.use_msc = use_msc
        self.use_ds_attention = use_ds_attention
        self.attentions = nn.ModuleList([
            DSAttentionOptimized(channels)
            if use_ds_attention else nn.Identity()
            for channels in self.channels
        ])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        if use_msc:
            self.classifier = MultiscaleClassifierOptimized(
                self.channels,
                num_classes,
                dropout=dropout,
                projection_dim=projection_dim,
            )
            self.feature_dim = self.classifier.feature_dim
        else:
            self.feature_dim = self.channels[-1] * 2
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(512, num_classes),
            )
        self._enforce_parameter_budget()

    def _dual_pool(self, feature_map):
        avg = torch.flatten(self.avgpool(feature_map), 1)
        maximum = torch.flatten(self.maxpool(feature_map), 1)
        return torch.cat([avg, maximum], dim=1)

    def forward(self, x, return_features=False, return_dict=False):
        feature_maps = self._forward_backbone(x, collect_multiscale=True)
        attended = [
            attention(feature_map)
            for attention, feature_map in zip(self.attentions, feature_maps)
        ]
        if self.use_msc:
            logits, scale_logits, features = self.classifier(attended)
        else:
            features = self._dual_pool(attended[-1])
            logits = self.classifier(features)
            scale_logits = []
        if return_dict:
            return {
                'logits': logits,
                'features': features,
                'scale_logits': scale_logits,
            }
        if return_features:
            return logits, features
        if self.use_msc:
            return logits, scale_logits
        return logits


class _MobileNetV3LargeBase(_MobileNetV3SmallBase):
    """Shared full-width pretrained MobileNetV3-Large feature extractor."""

    channels = [40, 112, 960]
    pretrained_weights_name = 'MobileNet_V3_Large_Weights.DEFAULT'

    def __init__(self, pretrained_backbone='imagenet',
                 max_model_parameters=MOBILENET_MAX_PARAMETERS):
        nn.Module.__init__(self)
        if pretrained_backbone not in {'imagenet', 'none'}:
            raise ValueError(
                "pretrained_backbone must be one of: imagenet, none"
            )
        weights = (
            MobileNet_V3_Large_Weights.DEFAULT
            if pretrained_backbone == 'imagenet' else None
        )
        try:
            source_model = mobilenet_v3_large(weights=weights)
        except Exception as exc:
            if pretrained_backbone == 'imagenet':
                raise RuntimeError(
                    "failed to load MobileNetV3-Large ImageNet weights; "
                    "download/cache the official torchvision weights or "
                    "explicitly use pretrained_backbone='none'"
                ) from exc
            raise
        self.backbone = source_model.features
        self.source_classifier = source_model.classifier
        self.pretrained_backbone = pretrained_backbone
        self.max_model_parameters = int(max_model_parameters)
        self._backbone_frozen = False

    def _forward_backbone(self, x, collect_multiscale=False):
        feature_maps = []
        capture_indices = {6, 12, 16}
        for index, block in enumerate(self.backbone):
            x = block(x)
            if collect_multiscale and index in capture_indices:
                feature_maps.append(x)
        if collect_multiscale:
            if len(feature_maps) != 3:
                raise RuntimeError(
                    "unexpected torchvision MobileNetV3-Large feature layout"
                )
            return feature_maps
        return x


class MobileNetV3LargeBaseline(_MobileNetV3LargeBase):
    """Full MobileNetV3-Large backbone with a budget-friendly FER head."""

    def __init__(self, num_classes=7, dropout=0.2,
                 pretrained_backbone='imagenet',
                 max_model_parameters=MOBILENET_MAX_PARAMETERS, **_kwargs):
        super().__init__(pretrained_backbone, max_model_parameters)
        self.model_size = 'mobilenet_v3_large_baseline'
        self.use_msc = False
        self.use_ds_attention = False
        self.feature_dim = self.channels[-1]
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        del self.source_classifier
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes),
        )
        self._enforce_parameter_budget()

    def forward(self, x, return_features=False, return_dict=False):
        features = torch.flatten(self.avgpool(self._forward_backbone(x)), 1)
        logits = self.classifier(features)
        if return_dict:
            return {'logits': logits, 'features': features, 'scale_logits': []}
        if return_features:
            return logits, features
        return logits


class MobileNetV3LargeMFER(_MobileNetV3LargeBase):
    """Full Large backbone with lightweight DSA and three-scale MSC."""

    def __init__(self, num_classes=7, dropout=0.3,
                 use_ds_attention=True, use_msc=True,
                 attention_type=None, dynamic_scale_fusion=False,
                 pretrained_backbone='imagenet', projection_dim=128,
                 max_model_parameters=MOBILENET_MAX_PARAMETERS, **_kwargs):
        super().__init__(pretrained_backbone, max_model_parameters)
        self.model_size = 'mobilenet_v3_large_mfer'
        del self.source_classifier
        self.use_msc = use_msc
        self.attention_type = attention_type or (
            'dsa' if use_ds_attention else 'none'
        )
        self.use_ds_attention = self.attention_type == 'dsa'
        self.dynamic_scale_fusion = dynamic_scale_fusion
        if self.attention_type not in {
                'none', 'dsa', 'coordinate', 'eca', 'hybrid', 'simam'}:
            raise ValueError(f'unsupported attention type: {self.attention_type}')
        self.attentions = nn.ModuleList([
            self._make_attention(index, channels)
            for index, channels in enumerate(self.channels)
        ])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        if use_msc:
            self.classifier = MultiscaleClassifierOptimized(
                self.channels, num_classes, dropout=dropout,
                projection_dim=projection_dim,
                dynamic_scale_fusion=dynamic_scale_fusion,
            )
            self.feature_dim = self.classifier.feature_dim
        else:
            self.feature_dim = self.channels[-1] * 2
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(256, num_classes),
            )
        self._enforce_parameter_budget()

    def _make_attention(self, index, channels):
        if self.attention_type == 'none':
            return nn.Identity()
        if self.attention_type == 'dsa':
            # The quadratic 960-channel value projection is too expensive.
            return DSAttentionOptimized(channels) if index < 2 else nn.Identity()
        if self.attention_type == 'coordinate':
            return CoordinateAttention(channels)
        if self.attention_type == 'eca':
            return EfficientChannelAttention(channels)
        if self.attention_type == 'hybrid':
            return (
                CoordinateAttention(channels)
                if index < 2 else EfficientChannelAttention(channels)
            )
        return SimAM()

    def _dual_pool(self, feature_map):
        return torch.cat([
            torch.flatten(self.avgpool(feature_map), 1),
            torch.flatten(self.maxpool(feature_map), 1),
        ], dim=1)

    def forward(self, x, return_features=False, return_dict=False):
        feature_maps = self._forward_backbone(x, collect_multiscale=True)
        attended = [
            attention(feature_map)
            for attention, feature_map in zip(self.attentions, feature_maps)
        ]
        if self.use_msc:
            logits, scale_logits, features = self.classifier(attended)
        else:
            features = self._dual_pool(attended[-1])
            logits = self.classifier(features)
            scale_logits = []
        if return_dict:
            return {
                'logits': logits,
                'features': features,
                'scale_logits': scale_logits,
            }
        if return_features:
            return logits, features
        if self.use_msc:
            return logits, scale_logits
        return logits


class SemanticMaskAdapter(nn.Module):
    """Predict semantic face regions and gate early StarNet features."""

    num_mask_classes = 4
    foreground_classes = 3

    def __init__(self, stage_channels, num_classes=7, dropout=0.3,
                 fusion_mode='gate', gradient_mode='joint',
                 region_dims=(48, 48, 48)):
        super().__init__()
        if len(stage_channels) < 2:
            raise ValueError('semantic masking requires at least two stages')
        if fusion_mode not in {'gate', 'region_pool', 'hybrid'}:
            raise ValueError(
                'mask fusion mode must be gate, region_pool, or hybrid'
            )
        if gradient_mode not in {'joint', 'isolated'}:
            raise ValueError('mask gradient mode must be joint or isolated')
        region_dims = tuple(int(dimension) for dimension in region_dims)
        if len(region_dims) != self.foreground_classes:
            raise ValueError('mask region dims must contain three values')
        if any(dimension <= 0 for dimension in region_dims):
            raise ValueError('mask region dims must be positive')
        first_channels, second_channels = stage_channels[:2]
        self.fusion_mode = fusion_mode
        self.gradient_mode = gradient_mode
        self.region_dims = region_dims
        self.fusion_strength = 1.0
        self.mask_head = nn.Sequential(
            nn.Conv2d(
                first_channels, first_channels, 3, padding=1,
                groups=first_channels, bias=False,
            ),
            nn.BatchNorm2d(first_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(first_channels, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, self.num_mask_classes, 1),
        )
        if fusion_mode in {'gate', 'hybrid'}:
            self.region_gain_stage1 = nn.Parameter(torch.zeros(
                self.foreground_classes, first_channels
            ))
            self.region_gain_stage2 = nn.Parameter(torch.zeros(
                self.foreground_classes, second_channels
            ))
        if fusion_mode in {'region_pool', 'hybrid'}:
            pooled_channels = first_channels + second_channels
            self.region_projectors = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(pooled_channels, dimension),
                    nn.LayerNorm(dimension),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for dimension in region_dims
            ])
            region_feature_dim = sum(region_dims)
            self.region_classifier = nn.Sequential(
                nn.LayerNorm(region_feature_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(region_feature_dim, num_classes),
            )
            nn.init.zeros_(self.region_classifier[-1].weight)
            nn.init.zeros_(self.region_classifier[-1].bias)

    def set_fusion_strength(self, strength):
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError('mask fusion strength must be in [0, 1]')
        self.fusion_strength = strength

    def predict(self, feature_map):
        mask_input = (
            feature_map.detach()
            if self.gradient_mode == 'isolated' else feature_map
        )
        logits = self.mask_head(mask_input)
        return logits, logits.softmax(dim=1)

    @staticmethod
    def _gate(feature_map, probabilities, region_gain, strength):
        if probabilities.shape[-2:] != feature_map.shape[-2:]:
            probabilities = F.interpolate(
                probabilities,
                size=feature_map.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        foreground = probabilities[:, 1:]
        gain = torch.tanh(region_gain).view(
            1, region_gain.shape[0], region_gain.shape[1], 1, 1
        )
        modulation = (foreground.unsqueeze(2) * gain).sum(dim=1)
        return feature_map * (1.0 + strength * modulation)

    @staticmethod
    def _pool_region(feature_map, probability):
        if probability.shape[-2:] != feature_map.shape[-2:]:
            probability = F.interpolate(
                probability,
                size=feature_map.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        numerator = (feature_map * probability).sum(dim=(-2, -1))
        denominator = probability.sum(dim=(-2, -1)).clamp_min(1e-6)
        return numerator / denominator

    def _region_features(self, feature_maps, probabilities):
        projected = []
        for region_index, projector in enumerate(self.region_projectors):
            probability = probabilities[:, region_index + 1:region_index + 2]
            pooled = torch.cat([
                self._pool_region(feature_maps[0], probability),
                self._pool_region(feature_maps[1], probability),
            ], dim=1)
            projected.append(projector(pooled))
        return torch.cat(projected, dim=1)

    def apply_probabilities(self, feature_maps, probabilities):
        if len(feature_maps) != 3:
            raise ValueError('semantic masking expects three feature stages')
        classification_probabilities = (
            probabilities.detach()
            if self.gradient_mode == 'isolated' else probabilities
        )
        enhanced = list(feature_maps)
        if (
            self.fusion_mode in {'gate', 'hybrid'}
            and self.fusion_strength > 0.0
        ):
            enhanced[0] = self._gate(
                enhanced[0], classification_probabilities,
                self.region_gain_stage1, self.fusion_strength,
            )
            enhanced[1] = self._gate(
                enhanced[1], classification_probabilities,
                self.region_gain_stage2, self.fusion_strength,
            )
        region_features = None
        region_logits = None
        if (
            self.fusion_mode in {'region_pool', 'hybrid'}
            and self.fusion_strength > 0.0
        ):
            region_features = self._region_features(
                feature_maps, classification_probabilities
            )
            region_logits = (
                self.fusion_strength
                * self.region_classifier(region_features)
            )
        return enhanced, region_features, region_logits

    def forward(self, feature_maps):
        logits, probabilities = self.predict(feature_maps[0])
        enhanced, region_features, region_logits = (
            self.apply_probabilities(feature_maps, probabilities)
        )
        return (
            enhanced,
            logits,
            probabilities,
            region_features,
            region_logits,
        )


class SemanticValenceAdapter(SemanticMaskAdapter):
    """Weakly supervised positive/negative evidence inside face regions."""

    num_valence_classes = 2

    def __init__(self, stage_channels, num_classes=7, dropout=0.3,
                 fusion_mode='gate', gradient_mode='isolated',
                 region_dims=(48, 48, 48), topk_ratio=0.25,
                 gate_mode='mouth'):
        super().__init__(
            stage_channels,
            num_classes=num_classes,
            dropout=dropout,
            fusion_mode=fusion_mode,
            gradient_mode=gradient_mode,
            region_dims=region_dims,
        )
        if not 0.0 < float(topk_ratio) <= 1.0:
            raise ValueError('valence top-k ratio must be in (0, 1]')
        if gate_mode not in {'none', 'equal', 'mouth'}:
            raise ValueError('valence gate mode must be none, equal, or mouth')
        first_channels, second_channels = stage_channels[:2]
        self.valence_topk_ratio = float(topk_ratio)
        self.valence_gate_mode = gate_mode
        self.valence_fusion_strength = 1.0
        self.valence_mask_head = nn.Sequential(
            nn.Conv2d(
                first_channels, first_channels, 3, padding=1,
                groups=first_channels, bias=False,
            ),
            nn.BatchNorm2d(first_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(first_channels, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, self.num_valence_classes, 1),
        )
        self.valence_gain_stage1 = nn.Parameter(torch.zeros(
            self.num_valence_classes, self.foreground_classes, first_channels
        ))
        self.valence_gain_stage2 = nn.Parameter(torch.zeros(
            self.num_valence_classes, self.foreground_classes, second_channels
        ))
        region_weights = {
            'none': (0.0, 0.0, 0.0),
            'equal': (1.0, 1.0, 1.0),
            'mouth': (0.4, 0.7, 1.0),
        }[gate_mode]
        self.register_buffer(
            'valence_region_weights',
            torch.tensor(region_weights, dtype=torch.float32),
        )
        self.register_buffer(
            'valence_pool_weights',
            torch.ones(self.foreground_classes, dtype=torch.float32),
        )
        self.valence_classifier = nn.Linear(
            self.num_valence_classes * self.foreground_classes,
            num_classes,
        )
        nn.init.zeros_(self.valence_classifier.weight)
        nn.init.zeros_(self.valence_classifier.bias)

    def set_valence_fusion_strength(self, strength):
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError('valence fusion strength must be in [0, 1]')
        self.valence_fusion_strength = strength

    def predict_valence(self, feature_map, semantic_probabilities):
        valence_input = (
            feature_map.detach()
            if self.gradient_mode == 'isolated' else feature_map
        )
        logits = self.valence_mask_head(valence_input)
        semantic_for_valence = (
            semantic_probabilities.detach()
            if self.gradient_mode == 'isolated' else semantic_probabilities
        )
        foreground = semantic_for_valence[:, 1:].sum(
            dim=1, keepdim=True
        ).clamp(0.0, 1.0)
        probabilities = logits.softmax(dim=1) * foreground
        return logits, probabilities, semantic_for_valence

    def masked_topk_pool(self, logits, region_probability):
        if region_probability.shape[-2:] != logits.shape[-2:]:
            region_probability = F.interpolate(
                region_probability,
                size=logits.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        spatial_size = logits.shape[-2] * logits.shape[-1]
        count = max(1, int(math.ceil(spatial_size * self.valence_topk_ratio)))
        masked_logits = logits + region_probability.clamp_min(1e-6).log()
        return masked_logits.flatten(2).topk(count, dim=-1).values.mean(dim=-1)

    def _valence_region_scores(self, logits, semantic_probabilities):
        return torch.stack([
            self.masked_topk_pool(
                logits,
                semantic_probabilities[:, index + 1:index + 2],
            )
            for index in range(self.foreground_classes)
        ], dim=-1)

    @staticmethod
    def _valence_gate(feature_map, valence_probabilities,
                      semantic_probabilities, gains, region_weights,
                      strength):
        if valence_probabilities.shape[-2:] != feature_map.shape[-2:]:
            valence_probabilities = F.interpolate(
                valence_probabilities,
                size=feature_map.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        if semantic_probabilities.shape[-2:] != feature_map.shape[-2:]:
            semantic_probabilities = F.interpolate(
                semantic_probabilities,
                size=feature_map.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        foreground = semantic_probabilities[:, 1:].sum(
            dim=1, keepdim=True
        ).clamp_min(1e-6)
        raw_valence = valence_probabilities / foreground
        regions = semantic_probabilities[:, 1:]
        activation = raw_valence.unsqueeze(2) * regions.unsqueeze(1)
        activation = activation * region_weights.view(1, 1, -1, 1, 1)
        bounded_gains = torch.tanh(gains).view(
            1, gains.shape[0], gains.shape[1], gains.shape[2], 1, 1
        )
        modulation = (activation.unsqueeze(3) * bounded_gains).sum(dim=(1, 2))
        return feature_map * (1.0 + strength * modulation)

    def apply_valence(self, feature_maps, semantic_probabilities,
                      valence_probabilities, valence_region_scores):
        classification_valence = (
            valence_probabilities.detach()
            if self.gradient_mode == 'isolated' else valence_probabilities
        )
        classification_semantic = (
            semantic_probabilities.detach()
            if self.gradient_mode == 'isolated' else semantic_probabilities
        )
        enhanced = list(feature_maps)
        if (
            self.valence_gate_mode != 'none'
            and self.valence_fusion_strength > 0.0
        ):
            enhanced[0] = self._valence_gate(
                enhanced[0], classification_valence,
                classification_semantic, self.valence_gain_stage1,
                self.valence_region_weights, self.valence_fusion_strength,
            )
            enhanced[1] = self._valence_gate(
                enhanced[1], classification_valence,
                classification_semantic, self.valence_gain_stage2,
                self.valence_region_weights, self.valence_fusion_strength,
            )
        classifier_scores = (
            valence_region_scores.detach()
            if self.gradient_mode == 'isolated' else valence_region_scores
        )
        class_logits = self.valence_fusion_strength * self.valence_classifier(
            classifier_scores.flatten(1)
        )
        return enhanced, class_logits

    def apply_probabilities(self, feature_maps, probabilities):
        enhanced, region_features, region_logits = super().apply_probabilities(
            feature_maps, probabilities
        )
        valence_logits, valence_probabilities, semantic_for_valence = (
            self.predict_valence(feature_maps[0], probabilities)
        )
        region_scores = self._valence_region_scores(
            valence_logits, semantic_for_valence
        )
        enhanced, class_logits = self.apply_valence(
            enhanced, semantic_for_valence, valence_probabilities,
            region_scores,
        )
        return {
            'feature_maps': enhanced,
            'region_features': region_features,
            'region_logits': region_logits,
            'valence_mask_logits': valence_logits,
            'valence_mask_probabilities': valence_probabilities,
            'valence_logits': (
                region_scores * self.valence_pool_weights.view(1, 1, -1)
            ).sum(dim=-1) / self.valence_pool_weights.sum().clamp_min(1e-6),
            'valence_region_scores': region_scores,
            'valence_class_logits': class_logits,
        }

    def forward(self, feature_maps):
        semantic_logits, semantic_probabilities = self.predict(feature_maps[0])
        output = self.apply_probabilities(feature_maps, semantic_probabilities)
        output.update({
            'semantic_logits': semantic_logits,
            'semantic_probabilities': semantic_probabilities,
        })
        return output


class MaskV3LocalRefiner(nn.Module):
    """Quadrant-local residual masking inspired by MSE-LAM."""

    def __init__(self, channels, kernel_size, hidden_width=176,
                 num_mask_classes=4):
        super().__init__()
        if hidden_width % 8 != 0:
            raise ValueError('Mask-V3 local width must be divisible by eight')
        self.channels = int(channels)
        self.hidden_width = int(hidden_width)
        self.num_mask_classes = int(num_mask_classes)
        branch_width = hidden_width // 8
        self.in_projection = nn.Conv2d(channels, hidden_width, 1, bias=False)
        self.in_norm = nn.BatchNorm2d(hidden_width)
        self.depthwise = nn.Conv2d(
            hidden_width, hidden_width, kernel_size,
            padding=kernel_size // 2, groups=hidden_width, bias=False,
        )
        self.local_projection = nn.Conv2d(
            hidden_width, hidden_width, 1, bias=False,
        )
        self.local_norm = nn.BatchNorm2d(hidden_width)
        self.quadrant_masks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_width, branch_width, 1, bias=False),
                nn.BatchNorm2d(branch_width),
                nn.SiLU(inplace=False),
                nn.Conv2d(branch_width, num_mask_classes, 1),
            )
            for _ in range(4)
        ])
        self.output_projection = nn.Sequential(
            nn.SiLU(inplace=False),
            nn.Conv2d(hidden_width, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.output_projection[-1].weight)
        nn.init.zeros_(self.output_projection[-1].bias)
        self.region_gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _quadrants(feature):
        height, width = feature.shape[-2:]
        if height % 2 or width % 2:
            raise ValueError(
                f'Mask-V3 local features need even spatial sizes, got '
                f'{height}x{width}'
            )
        half_height, half_width = height // 2, width // 2
        return (
            feature[..., :half_height, :half_width],
            feature[..., :half_height, half_width:],
            feature[..., half_height:, :half_width],
            feature[..., half_height:, half_width:],
        )

    @staticmethod
    def _join_quadrants(parts):
        top = torch.cat(parts[:2], dim=-1)
        bottom = torch.cat(parts[2:], dim=-1)
        return torch.cat([top, bottom], dim=-2)

    def forward(self, feature, fusion_strength=1.0,
                detach_mask_input=False):
        mask_input = feature.detach() if detach_mask_input else feature
        hidden = self.in_projection(mask_input)
        hidden = F.silu(self.in_norm(hidden), inplace=True)
        hidden = self.depthwise(hidden)
        hidden = self.local_projection(hidden)
        hidden = F.silu(self.local_norm(hidden), inplace=True)
        mask_parts = [
            head(part)
            for head, part in zip(self.quadrant_masks,
                                  self._quadrants(hidden))
        ]
        mask_logits = self._join_quadrants(mask_parts)
        probabilities = mask_logits.softmax(dim=1)
        foreground = probabilities[:, 1:].sum(dim=1, keepdim=True)
        gate = torch.tanh(self.region_gain) * foreground
        enhanced = feature * (1.0 + float(fusion_strength) * gate)
        enhanced = enhanced + float(fusion_strength) * self.output_projection(
            hidden
        )
        return enhanced, mask_logits


class MaskV3ResidualMaskDecoder(nn.Module):
    """U-Net-like semantic residual decoder from Residual Masking Network."""

    def __init__(self, stage1_channels, stage2_channels, residual_width=224,
                 num_mask_classes=4):
        super().__init__()
        self.stage1_projection = nn.Conv2d(
            stage1_channels, residual_width, 1, bias=False
        )
        self.stage2_projection = nn.Conv2d(
            stage2_channels, residual_width, 1, bias=False
        )
        self.mask_projection = nn.Conv2d(
            num_mask_classes, 32, 1, bias=False
        )
        fused_channels = residual_width * 2 + 32
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_channels, residual_width, 1, bias=False),
            nn.BatchNorm2d(residual_width),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                residual_width, residual_width, 3,
                padding=1, groups=residual_width, bias=False,
            ),
            nn.BatchNorm2d(residual_width),
            nn.SiLU(inplace=True),
            # Grouped pointwise projection keeps the full residual width
            # while leaving enough room for the token and reconstruction heads.
            nn.Conv2d(
                residual_width, residual_width, 1,
                groups=2 if residual_width % 2 == 0 else 1,
                bias=False,
            ),
            nn.BatchNorm2d(residual_width),
            nn.SiLU(inplace=True),
        )
        self.mask_output = nn.Conv2d(
            residual_width, num_mask_classes, 1
        )
        self.feature_residual = nn.Sequential(
            nn.Conv2d(residual_width, stage1_channels, 1, bias=False),
            nn.BatchNorm2d(stage1_channels),
        )
        nn.init.zeros_(self.mask_output.weight)
        nn.init.zeros_(self.mask_output.bias)
        nn.init.zeros_(self.feature_residual[-1].weight)
        nn.init.zeros_(self.feature_residual[-1].bias)

    def forward(self, stage1, stage2, semantic_logits,
                fusion_strength=1.0):
        stage2 = F.interpolate(
            self.stage2_projection(stage2), size=stage1.shape[-2:],
            mode='bilinear', align_corners=False,
        )
        stage1 = self.stage1_projection(stage1)
        semantic = self.mask_projection(semantic_logits)
        fused = self.fuse(torch.cat([stage1, stage2, semantic], dim=1))
        residual_logits = self.mask_output(fused)
        refined_logits = semantic_logits + float(fusion_strength) * residual_logits
        feature_residual = float(fusion_strength) * self.feature_residual(fused)
        return refined_logits, feature_residual


class MaskV3MaskedAttention(nn.Module):
    """Small additive-bias attention used for region support tokens."""

    def __init__(self, embed_dim, num_heads=4, dropout=0.0):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError('Mask-V3 token dim must divide attention heads')
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.output = nn.Linear(embed_dim, embed_dim)
        self.dropout = float(dropout)

    def forward(self, queries, context, bias=None):
        batch, query_count, _ = queries.shape
        context_count = context.shape[1]
        query = self.query(queries).view(
            batch, query_count, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.key(context).view(
            batch, context_count, self.num_heads, self.head_dim
        ).transpose(1, 2)
        value = self.value(context).view(
            batch, context_count, self.num_heads, self.head_dim
        ).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        if bias is not None:
            scores = scores + bias.unsqueeze(1)
        weights = scores.softmax(dim=-1)
        if self.training and self.dropout > 0.0:
            weights = F.dropout(weights, p=self.dropout)
        attended = torch.matmul(weights, value).transpose(1, 2).reshape(
            batch, query_count, self.embed_dim
        )
        return self.output(attended), weights.mean(dim=1)


class MaskV3TokenAdapter(nn.Module):
    """Class-specific region tokens inspired by TokenMasking-WSSS/EMAT."""

    def __init__(self, stage_channels, num_classes=7, token_dim=192,
                 num_heads=4, region_dims=(96, 128, 192), dropout=0.3,
                 token_dropout=0.25):
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_classes = int(num_classes)
        self.token_dropout = float(token_dropout)
        self.region_dims = tuple(int(value) for value in region_dims)
        pooled_channels = sum(stage_channels[:2])
        self.region_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(pooled_channels, dimension),
                nn.LayerNorm(dimension),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dimension, token_dim),
            )
            for dimension in self.region_dims
        ])
        self.spatial_projection = nn.Linear(stage_channels[0], token_dim)
        self.class_tokens = nn.Parameter(torch.zeros(num_classes, token_dim))
        nn.init.normal_(self.class_tokens, std=0.02)
        self.relation_norm = nn.LayerNorm(token_dim)
        self.relation_attention = MaskV3MaskedAttention(
            token_dim, num_heads, dropout=dropout * 0.5
        )
        self.relation_ffn = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )
        self.cross_norm = nn.LayerNorm(token_dim)
        self.cross_attention = MaskV3MaskedAttention(
            token_dim, num_heads, dropout=dropout * 0.5
        )
        self.cross_ffn = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 2, token_dim),
        )
        # One scalar per emotion token, yielding [B, num_classes].
        self.token_classifier = nn.Linear(token_dim, 1)
        self.map_key = nn.Linear(token_dim, token_dim, bias=False)
        self.support_key = nn.Linear(token_dim, token_dim, bias=False)
        nn.init.zeros_(self.token_classifier.weight)
        nn.init.zeros_(self.token_classifier.bias)

    def make_keep_mask(self, labels, labels_a=None, labels_b=None):
        if labels is None:
            return None
        batch = labels.shape[0]
        keep = torch.ones(
            batch, self.num_classes, dtype=torch.bool, device=labels.device
        )
        if not self.training or self.token_dropout <= 0.0:
            return keep
        keep = torch.rand_like(keep, dtype=torch.float32) >= self.token_dropout
        source_labels = [labels]
        if labels_a is not None:
            source_labels.append(labels_a)
        if labels_b is not None:
            source_labels.append(labels_b)
        for source in source_labels:
            keep.scatter_(1, source.reshape(-1, 1).long(), True)
        return keep

    @staticmethod
    def _pool_region(feature, probability):
        if probability.shape[-2:] != feature.shape[-2:]:
            probability = F.interpolate(
                probability, size=feature.shape[-2:], mode='bilinear',
                align_corners=False,
            )
        denominator = probability.sum(dim=(-2, -1)).clamp_min(1e-6)
        return (feature * probability).sum(dim=(-2, -1)) / denominator

    def _region_tokens(self, feature_maps, probabilities):
        tokens = []
        for region_index, projector in enumerate(self.region_projectors):
            probability = probabilities[:, region_index + 1:region_index + 2]
            pooled = torch.cat([
                self._pool_region(feature_maps[0], probability),
                self._pool_region(feature_maps[1], probability),
            ], dim=1)
            tokens.append(projector(pooled))
        # Each region is represented at both resolutions.
        return torch.stack(
            [tokens[0], tokens[1], tokens[2], tokens[0], tokens[1], tokens[2]],
            dim=1,
        )

    def forward(self, feature_maps, probabilities, keep_mask=None):
        batch = feature_maps[0].shape[0]
        support = self._region_tokens(feature_maps, probabilities)
        relation_input = self.relation_norm(support)
        relation_output, _ = self.relation_attention(
            relation_input, relation_input
        )
        support = support + relation_output
        support = support + self.relation_ffn(support)

        pooled_spatial = F.adaptive_avg_pool2d(feature_maps[0], (7, 7))
        spatial = self.spatial_projection(
            pooled_spatial.flatten(2).transpose(1, 2)
        )
        context = torch.cat([support, spatial], dim=1)
        region_scores = probabilities[:, 1:].mean(dim=(-2, -1))
        support_scores = region_scores.repeat(1, 2).clamp_min(1e-4)
        support_bias = support_scores.log().unsqueeze(1)
        spatial_bias = torch.zeros(
            batch, 1, spatial.shape[1], device=spatial.device,
            dtype=spatial.dtype,
        )
        context_bias = torch.cat([support_bias, spatial_bias], dim=-1)
        context_bias = context_bias.expand(
            batch, self.num_classes, context.shape[1]
        )

        queries = self.class_tokens.unsqueeze(0).expand(batch, -1, -1)
        if keep_mask is None:
            keep_mask = torch.ones(
                batch, self.num_classes, dtype=torch.bool,
                device=queries.device,
            )
        queries = queries * keep_mask.unsqueeze(-1).to(queries.dtype)
        attended, _ = self.cross_attention(
            self.cross_norm(queries), context, context_bias
        )
        class_features = queries + attended
        class_features = class_features + self.cross_ffn(class_features)
        class_features = class_features * keep_mask.unsqueeze(-1).to(
            class_features.dtype
        )
        token_logits = self.token_classifier(class_features).squeeze(-1)
        token_logits = token_logits * keep_mask.to(token_logits.dtype)

        spatial_keys = self.map_key(spatial)
        map_scores = torch.matmul(
            self.class_tokens.unsqueeze(0), spatial_keys.transpose(1, 2)
        ) / (self.token_dim ** 0.5)
        attention_maps = map_scores.softmax(dim=-1).view(
            batch, self.num_classes, 7, 7
        )
        attention_maps = F.interpolate(
            attention_maps, size=(28, 28), mode='bilinear',
            align_corners=False,
        )
        support_keys = self.support_key(support)
        region_attention = torch.matmul(
            class_features, support_keys.transpose(1, 2)
        ).softmax(dim=-1)
        return {
            'class_token_features': class_features,
            'class_attention_maps': attention_maps,
            'class_region_attention': region_attention,
            'class_token_logits': token_logits,
            'token_keep_mask': keep_mask,
        }


class MaskV3ReconstructionHead(nn.Module):
    """Single-frame region reconstruction auxiliary head."""

    def __init__(self, channels, hidden=64):
        super().__init__()
        self.heads = nn.ModuleList()
        for channel in channels[:2]:
            self.heads.append(nn.Sequential(
                nn.Conv2d(channel, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden,
                          bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, channel, 1),
            ))

    def forward(self, feature_maps, probabilities):
        foreground = probabilities[:, 1:].sum(dim=1, keepdim=True)
        mouth = probabilities[:, 3:4]
        mask = (foreground * 0.5 + mouth * 0.5)
        predictions = []
        targets = []
        masks = []
        for feature, head in zip(feature_maps[:2], self.heads):
            region_mask = F.interpolate(
                mask, size=feature.shape[-2:], mode='bilinear',
                align_corners=False,
            )
            random_mask = (torch.rand_like(region_mask) < 0.5).to(
                region_mask.dtype
            ) * region_mask
            masked_feature = feature * (1.0 - random_mask)
            predictions.append(head(masked_feature))
            targets.append(feature.detach())
            masks.append(random_mask)
        return {
            'predictions': predictions,
            'targets': targets,
            'masks': masks,
        }


class SemanticMaskV3Adapter(nn.Module):
    """MSE-LAM, residual-mask and region-token adapter for StarNet-S1."""

    def __init__(self, stage_channels, num_classes=7, dropout=0.3,
                 gradient_mode='isolated', v3_mode='full', token_dim=192,
                 attention_heads=4, local_width=176, residual_width=224,
                 region_dims=(96, 128, 192), token_dropout=0.25):
        super().__init__()
        if v3_mode not in {
                'token_only', 'local_lam', 'residual', 'token_local', 'full'}:
            raise ValueError('unsupported Mask-V3 mode')
        self.gradient_mode = gradient_mode
        self.v3_mode = v3_mode
        self.fusion_strength = 1.0
        self.base = SemanticMaskAdapter(
            stage_channels, num_classes=num_classes, dropout=dropout,
            fusion_mode='gate', gradient_mode=gradient_mode,
            region_dims=(48, 48, 48),
        )
        self.use_local = v3_mode in {'local_lam', 'token_local', 'full'}
        self.use_residual = v3_mode in {'residual', 'full'}
        self.use_tokens = v3_mode in {
            'token_only', 'token_local', 'full'
        }
        self.local_refiners = nn.ModuleList([
            MaskV3LocalRefiner(stage_channels[0], 7, local_width),
            MaskV3LocalRefiner(stage_channels[1], 5, local_width),
        ]) if self.use_local else nn.ModuleList()
        self.residual_decoder = (
            MaskV3ResidualMaskDecoder(
                stage_channels[0], stage_channels[1], residual_width,
            ) if self.use_residual else None
        )
        self.token_adapter = (
            MaskV3TokenAdapter(
                stage_channels, num_classes=num_classes, token_dim=token_dim,
                num_heads=attention_heads, region_dims=region_dims,
                dropout=dropout, token_dropout=token_dropout,
            ) if self.use_tokens else None
        )
        self.reconstruction_head = (
            MaskV3ReconstructionHead(stage_channels)
            if v3_mode == 'full' else None
        )

    def set_fusion_strength(self, strength):
        if not 0.0 <= float(strength) <= 1.0:
            raise ValueError('Mask-V3 fusion strength must be in [0, 1]')
        self.fusion_strength = float(strength)
        self.base.set_fusion_strength(strength)

    def make_keep_mask(self, labels, labels_a=None, labels_b=None):
        if self.token_adapter is None:
            return None
        return self.token_adapter.make_keep_mask(labels, labels_a, labels_b)

    def set_token_dropout(self, probability):
        if self.token_adapter is not None:
            self.token_adapter.token_dropout = float(probability)

    def _apply_v3(self, feature_maps, base_logits, probabilities,
                  keep_mask=None, compute_reconstruction=True):
        enhanced, local_logits = list(feature_maps), []
        if self.use_local:
            for index, refiner in enumerate(self.local_refiners):
                enhanced[index], local_output = refiner(
                    enhanced[index], self.fusion_strength,
                    detach_mask_input=self.gradient_mode == 'isolated',
                )
                local_logits.append(local_output)
        refined_logits = base_logits
        if self.residual_decoder is not None:
            decoder_stage1 = (
                enhanced[0].detach()
                if self.gradient_mode == 'isolated' else enhanced[0]
            )
            decoder_stage2 = (
                enhanced[1].detach()
                if self.gradient_mode == 'isolated' else enhanced[1]
            )
            refined_logits, residual = self.residual_decoder(
                decoder_stage1, decoder_stage2, base_logits,
                self.fusion_strength
            )
            enhanced[0] = enhanced[0] + residual
        refined_probabilities = refined_logits.softmax(dim=1)
        token_output = None
        if self.token_adapter is not None:
            classification_probabilities = (
                refined_probabilities.detach()
                if self.gradient_mode == 'isolated' else refined_probabilities
            )
            token_output = self.token_adapter(
                enhanced, classification_probabilities, keep_mask
            )
        reconstruction = None
        if self.reconstruction_head is not None and self.training and compute_reconstruction:
            reconstruction = self.reconstruction_head(
                enhanced, refined_probabilities.detach()
                if self.gradient_mode == 'isolated' else refined_probabilities
            )
        return {
            'feature_maps': enhanced,
            'base_logits': base_logits,
            'base_probabilities': probabilities,
            'refined_logits': refined_logits,
            'refined_probabilities': refined_probabilities,
            'local_logits': local_logits,
            'token_output': token_output,
            'reconstruction': reconstruction,
        }

    def forward(self, feature_maps, keep_mask=None):
        base_features, base_logits, base_probabilities, _, _ = self.base(
            feature_maps
        )
        return self._apply_v3(
            base_features, base_logits, base_probabilities, keep_mask
        )

    def apply_probabilities(self, feature_maps, probabilities):
        base_features, _, _ = self.base.apply_probabilities(
            feature_maps, probabilities
        )
        base_logits = probabilities.clamp_min(1e-5).log()
        return self._apply_v3(
            base_features, base_logits, probabilities,
            compute_reconstruction=False,
        )


class TimmMFER(nn.Module):
    """Registered timm feature backbone with the project MSC interface."""

    depths = []
    expansion_ratio = 1
    input_size = 224

    def __init__(self, model_size, num_classes=7, dropout=0.3,
                 pretrained_backbone='imagenet', projection_dim=128,
                 use_msc=True,
                 mrffi_mode='none', mrffi_stages='last', use_eac=False,
                 rac_enabled=False, expert_mode='none',
                 expert_tau_list=(0.0, 0.5, 1.0),
                 hierarchy_mode='none',
                 mask_mode='none', mask_fusion_mode='gate',
                 mask_gate_mode='on',
                 mask_gradient_mode='joint',
                 mask_region_dims=(48, 48, 48),
                 mask_v3_mode='full', mask_v3_token_dim=192,
                 mask_v3_heads=4, mask_v3_local_width=176,
                 mask_v3_residual_width=224,
                 mask_v3_region_dims=(96, 128, 192),
                 mask_v3_token_dropout=0.25,
                 valence_topk_ratio=0.25, valence_gate_mode='mouth',
                 max_model_parameters=MOBILENET_MAX_PARAMETERS, **_kwargs):
        super().__init__()
        if model_size not in TIMM_MFER_MODELS:
            raise ValueError(f'unsupported timm MFER model: {model_size}')
        if pretrained_backbone not in {'imagenet', 'none'}:
            raise ValueError(
                "pretrained_backbone must be one of: imagenet, none"
            )
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(
                'timm==1.0.28 is required for timm_* MFER models'
            ) from exc

        self.model_size = model_size
        self.timm_model_name = TIMM_MFER_MODELS[model_size]
        self.timm_version = timm.__version__
        self.pretrained_backbone = pretrained_backbone
        self.pretrained_weights_name = self.timm_model_name
        self.max_model_parameters = int(max_model_parameters)
        if mask_mode == 'semantic_v3':
            self.max_model_parameters = min(
                self.max_model_parameters, 4_000_000
            )
        self.use_msc = bool(use_msc)
        self.use_ds_attention = False
        self.attention_type = 'none'
        self.mrffi_mode = mrffi_mode
        self.mrffi_stages = mrffi_stages
        self.wavelet_type = 'db1/haar'
        self.use_eac = bool(use_eac)
        self.rac_enabled = bool(rac_enabled)
        if expert_mode not in {'none', 'balpoe'}:
            raise ValueError("expert_mode must be 'none' or 'balpoe'")
        self.expert_mode = expert_mode
        self.expert_tau_list = tuple(float(value) for value in expert_tau_list)
        if hierarchy_mode not in {'none', 'valence_negative'}:
            raise ValueError(
                "hierarchy_mode must be 'none' or 'valence_negative'"
            )
        self.hierarchy_mode = hierarchy_mode
        self.mask_mode = mask_mode
        self.mask_fusion_mode = mask_fusion_mode
        if mask_gate_mode not in {'on', 'off'}:
            raise ValueError("mask_gate_mode must be 'on' or 'off'")
        self.mask_gate_mode = mask_gate_mode
        self.mask_gradient_mode = mask_gradient_mode
        self.mask_region_dims = tuple(int(value) for value in mask_region_dims)
        self._backbone_frozen = False
        if mrffi_mode not in {'none', 'local', 'wavelet'}:
            raise ValueError('mrffi_mode must be none, local, or wavelet')
        if mrffi_stages not in {'last', 'all'}:
            raise ValueError('mrffi_stages must be last or all')
        if mrffi_mode != 'none' and model_size != 'timm_starnet_s1':
            raise ValueError('MRFFI-Lite is only supported for StarNet-S1')
        if mask_mode not in {'none', 'semantic', 'semantic_v3', 'semantic_v4'}:
            raise ValueError(
                'mask_mode must be none, semantic, semantic_v3, or semantic_v4'
            )
        if (
            mask_mode == 'semantic'
            and model_size not in {
                'timm_starnet_s1', 'timm_starnet_s2', 'timm_starnet_s3'
            }
        ):
            raise ValueError(
                'semantic masking is only supported for StarNet-S1/S2/S3'
            )
        if (
            mask_mode in {'semantic_v3', 'semantic_v4'}
            and model_size != 'timm_starnet_s1'
        ):
            raise ValueError(
                f'{mask_mode} is only supported for StarNet-S1'
            )
        if not self.use_msc and (
            self.use_eac or self.rac_enabled or expert_mode != 'none'
            or hierarchy_mode != 'none'
        ):
            raise ValueError(
                'EAC, RAC, BalPoE, and hierarchy heads require MSC'
            )

        pretrained_overlay = starnet_pretrained_overlay(
            self.timm_model_name, pretrained_backbone
        )
        try:
            self.backbone = timm.create_model(
                self.timm_model_name,
                pretrained=pretrained_backbone == 'imagenet',
                features_only=True,
                out_indices=(-3, -2, -1),
                pretrained_cfg_overlay=pretrained_overlay,
            )
        except Exception as exc:
            if pretrained_backbone == 'imagenet':
                raise RuntimeError(
                    f'failed to load {self.timm_model_name} ImageNet weights; '
                    'check the prepared local weights or explicitly '
                    "use pretrained_backbone='none'"
                ) from exc
            raise RuntimeError(
                f'failed to create registered timm model '
                f'{self.timm_model_name}'
            ) from exc

        self.channels = list(self.backbone.feature_info.channels())
        self.feature_reductions = list(
            self.backbone.feature_info.reduction()
        )
        if len(self.channels) != 3 or len(self.feature_reductions) != 3:
            raise RuntimeError(
                f'{self.timm_model_name} did not expose three feature stages'
            )
        kernels = [7, 5, 3]
        active_indices = (
            set(range(3)) if mrffi_stages == 'all' else {2}
        )
        adapters = []
        self.mrffi_stage_config = []
        for index, (channels, reduction, kernel) in enumerate(zip(
                self.channels, self.feature_reductions, kernels)):
            enabled = mrffi_mode != 'none' and index in active_indices
            adapters.append(
                MRFFILite(channels, kernel, mode=mrffi_mode)
                if enabled else nn.Identity()
            )
            self.mrffi_stage_config.append({
                'stage': index + 1,
                'channels': channels,
                'reduction': reduction,
                'kernel_size': kernel,
                'enabled': enabled,
                'mode': mrffi_mode if enabled else 'none',
                'branch_channels': {
                    'wavelet': channels // 4,
                    'local': channels // 4,
                    'identity': channels // 2,
                },
            })
        self.mrffi_adapters = nn.ModuleList(adapters)
        # Keep the shared MSC initialization independent of optional heads so
        # seeded ablations start from identical backbone and classifier states.
        self.classifier = (
            MultiscaleClassifierOptimized(
                self.channels,
                num_classes,
                dropout=dropout,
                projection_dim=projection_dim,
                expert_mode=expert_mode,
                expert_tau_list=self.expert_tau_list,
            )
            if self.use_msc else Stage3GAPClassifier(
                self.channels[-1], num_classes, dropout=dropout
            )
        )
        self.feature_dim = self.classifier.feature_dim
        if hierarchy_mode == 'valence_negative':
            self.hierarchy_coarse_head = nn.Sequential(
                nn.LayerNorm(self.feature_dim),
                nn.Linear(self.feature_dim, 3),
            )
            self.hierarchy_subtype_head = nn.Sequential(
                nn.LayerNorm(self.feature_dim),
                nn.Linear(self.feature_dim, 4),
            )
            self.hierarchy_fusion = nn.Linear(7, num_classes)
            self.hierarchy_gain = nn.Parameter(torch.zeros(1))
            nn.init.zeros_(self.hierarchy_fusion.weight)
            nn.init.zeros_(self.hierarchy_fusion.bias)
        else:
            self.hierarchy_coarse_head = None
            self.hierarchy_subtype_head = None
            self.hierarchy_fusion = None
            self.register_parameter('hierarchy_gain', None)
        self.mask_v3_mode = mask_v3_mode
        self.mask_v3_token_dim = int(mask_v3_token_dim)
        self.mask_v3_heads = int(mask_v3_heads)
        self.mask_v3_local_width = int(mask_v3_local_width)
        self.mask_v3_residual_width = int(mask_v3_residual_width)
        self.mask_v3_region_dims = tuple(int(v) for v in mask_v3_region_dims)
        self.mask_v3_token_dropout = float(mask_v3_token_dropout)
        self.valence_topk_ratio = float(valence_topk_ratio)
        self.valence_gate_mode = valence_gate_mode
        if mask_mode == 'semantic':
            self.semantic_mask_adapter = SemanticMaskAdapter(
                self.channels,
                num_classes=num_classes,
                dropout=dropout,
                fusion_mode=mask_fusion_mode,
                gradient_mode=mask_gradient_mode,
                region_dims=self.mask_region_dims,
            )
        elif mask_mode == 'semantic_v3':
            if not self.timm_model_name.startswith('starnet_s1'):
                raise ValueError('Mask-V3 requires StarNet-S1')
            self.semantic_mask_adapter = SemanticMaskV3Adapter(
                self.channels,
                num_classes=num_classes,
                dropout=dropout,
                gradient_mode=mask_gradient_mode,
                v3_mode=mask_v3_mode,
                token_dim=self.mask_v3_token_dim,
                attention_heads=self.mask_v3_heads,
                local_width=self.mask_v3_local_width,
                residual_width=self.mask_v3_residual_width,
                region_dims=self.mask_v3_region_dims,
                token_dropout=self.mask_v3_token_dropout,
            )
        elif mask_mode == 'semantic_v4':
            self.semantic_mask_adapter = SemanticValenceAdapter(
                self.channels,
                num_classes=num_classes,
                dropout=dropout,
                fusion_mode=mask_fusion_mode,
                gradient_mode=mask_gradient_mode,
                region_dims=self.mask_region_dims,
                topk_ratio=self.valence_topk_ratio,
                gate_mode=self.valence_gate_mode,
            )
        else:
            self.semantic_mask_adapter = None
        if self.semantic_mask_adapter is not None and self.mask_gate_mode == 'off':
            self.semantic_mask_adapter.set_fusion_strength(0.0)
        self.semantic_mask_config = None
        if mask_mode == 'semantic':
            self.semantic_mask_config = {
                'classes': [
                    'background', 'face', 'upper_face', 'mouth'
                ],
                'source_stage': 1,
                'source_channels': self.channels[0],
                'source_reduction': self.feature_reductions[0],
                'gated_stages': [1, 2],
                'gated_channels': self.channels[:2],
                'head': 'dwconv3x3-bn-silu-conv1x1_32-bn-silu-conv1x1_4',
                'gain_initialization': 'zeros',
                'fusion_mode': mask_fusion_mode,
                'gate_mode': self.mask_gate_mode,
                'gradient_mode': mask_gradient_mode,
                'region_dims': list(self.mask_region_dims),
                'region_classifier_initialization': 'zeros',
            }
        elif mask_mode == 'semantic_v3':
            self.semantic_mask_config = {
                'version': 3,
                'classes': [
                    'background', 'face', 'upper_face', 'mouth'
                ],
                'mode': mask_v3_mode,
                'local_quadrants': 4,
                'local_stages': [1, 2],
                'local_kernels': [7, 5],
                'local_width': self.mask_v3_local_width,
                'residual_width': self.mask_v3_residual_width,
                'token_dim': self.mask_v3_token_dim,
                'attention_heads': self.mask_v3_heads,
                'region_dims': list(self.mask_v3_region_dims),
                'support_tokens': 6,
                'class_tokens': num_classes,
                'token_dropout': self.mask_v3_token_dropout,
                'spatial_tokens': [7, 7],
                'zero_initialized_residuals': True,
                'references': {
                    'mse_lam': 'Neurocomputing 2025',
                    'residual_masking': 'Pham et al. ICPR 2020/2021',
                    'token_masking_wsss': 'ICCV 2025',
                    'emat': 'GCPR 2025',
                    'mae_dfer': 'ACM MM 2023 auxiliary only',
                    'marlin': 'CVPR 2023 auxiliary only',
                    'emotion_fan': 'ICIP 2019 relation attention',
                },
                'reference_commits': {
                    'tokenmasking_wsss':
                        '3daaec734700a4c9578dd8ce7bedef7f917aed66',
                    'emat':
                        '7db92ea3f24a1a53fe529a17fbae028d97459d6d',
                },
            }
        elif mask_mode == 'semantic_v4':
            self.semantic_mask_config = {
                'version': 4,
                'classes': [
                    'background', 'face', 'upper_face', 'mouth'
                ],
                'valence_classes': ['positive', 'negative'],
                'valence_mapping': {
                    'positive': ['Happiness'],
                    'negative': [
                        'Fear', 'Disgust', 'Sadness', 'Anger'
                    ],
                    'ignored': ['Surprise', 'Neutral'],
                },
                'source_stage': 1,
                'gated_stages': [1, 2],
                'head': 'dwconv3x3-bn-silu-conv1x1_32-bn-silu-conv1x1_2',
                'semantic_fusion_mode': mask_fusion_mode,
                'gradient_mode': mask_gradient_mode,
                'valence_gate_mode': self.valence_gate_mode,
                'valence_region_weights': (
                    self.semantic_mask_adapter.valence_region_weights.tolist()
                ),
                'valence_pool_weights': (
                    self.semantic_mask_adapter.valence_pool_weights.tolist()
                ),
                'valence_topk_ratio': self.valence_topk_ratio,
                'zero_initialized_residuals': True,
                'pixel_supervision': False,
            }
        self._enforce_parameter_budget()

    def backbone_parameters(self):
        return self.backbone.parameters()

    def set_backbone_trainable(self, trainable):
        self._backbone_frozen = not trainable
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(trainable)
        if self._backbone_frozen:
            self._freeze_backbone_batch_norm()

    def _freeze_backbone_batch_norm(self):
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def train(self, mode=True):
        super().train(mode)
        if mode and self._backbone_frozen:
            self._freeze_backbone_batch_norm()
        return self

    def _enforce_parameter_budget(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        if total > self.max_model_parameters:
            raise ValueError(
                f'{self.model_size} has {total:,} parameters, exceeding '
                f'the configured limit of {self.max_model_parameters:,}'
            )

    def _forward_backbone(self, x, collect_multiscale=True):
        feature_maps = list(self.backbone(x))
        if len(feature_maps) != 3:
            raise RuntimeError(
                f'{self.timm_model_name} returned {len(feature_maps)} stages'
            )
        if collect_multiscale:
            return feature_maps
        return feature_maps[-1]

    def _adapt_feature_maps(self, feature_maps):
        return [
            adapter(feature_map)
            for adapter, feature_map in zip(
                self.mrffi_adapters, feature_maps
            )
        ]

    def _classify_feature_maps(self, feature_maps, region_features=None,
                               region_logits=None, token_output=None,
                               valence_output=None):
        classifier_output = self.classifier(
            feature_maps,
            return_experts=self.expert_mode == 'balpoe',
        )
        if len(classifier_output) == 4:
            logits, scale_logits, features, expert_logits = classifier_output
        else:
            logits, scale_logits, features = classifier_output
            expert_logits = []
        if region_logits is not None:
            logits = logits + region_logits
        output = {
            'logits': logits,
            'features': features,
            'scale_logits': scale_logits,
        }
        if expert_logits:
            output['expert_logits'] = expert_logits
            output['expert_taus'] = self.expert_tau_list
        if self.hierarchy_mode == 'valence_negative':
            coarse_logits = self.hierarchy_coarse_head(features)
            subtype_logits = self.hierarchy_subtype_head(features)
            hierarchy_input = torch.cat([coarse_logits, subtype_logits], dim=1)
            logits = logits + torch.tanh(self.hierarchy_gain) * self.hierarchy_fusion(
                hierarchy_input
            )
            output['logits'] = logits
            output['hierarchy_coarse_logits'] = coarse_logits
            output['hierarchy_subtype_logits'] = subtype_logits
        if region_features is not None:
            output['semantic_region_features'] = region_features
            output['semantic_region_logits'] = region_logits
        if token_output is not None:
            token_logits = token_output.get('class_token_logits')
            if token_logits is not None:
                logits = logits + token_logits
                output['logits'] = logits
            output.update(token_output)
        if valence_output is not None:
            valence_class_logits = valence_output.get('valence_class_logits')
            if valence_class_logits is not None:
                logits = output['logits'] + valence_class_logits
                output['logits'] = logits
            output.update(valence_output)
        if self.use_eac or self.rac_enabled:
            output['attention_maps'] = self.classifier.class_attention_map(
                feature_maps[-1], -1
            )
        return output

    def classify_with_semantic_probabilities(self, feature_maps,
                                             probabilities):
        """Repeat semantic gating and MSC without recomputing the backbone."""
        if self.semantic_mask_adapter is None:
            raise RuntimeError('semantic mask adapter is disabled')
        if self.mask_mode == 'semantic_v3':
            v3_output = self.semantic_mask_adapter.apply_probabilities(
                feature_maps, probabilities
            )
        if self.mask_mode == 'semantic_v4':
            v4_output = self.semantic_mask_adapter.apply_probabilities(
                feature_maps, probabilities
            )
            return self._classify_feature_maps(
                v4_output['feature_maps'],
                v4_output['region_features'],
                v4_output['region_logits'],
                valence_output={
                    key: value for key, value in v4_output.items()
                    if key.startswith('valence_')
                },
            )
            return self._classify_feature_maps(
                v3_output['feature_maps'], token_output=(
                    v3_output['token_output'] or {}
                )
            )
        enhanced, region_features, region_logits = (
            self.semantic_mask_adapter.apply_probabilities(
                feature_maps, probabilities
            )
        )
        return self._classify_feature_maps(
            enhanced, region_features, region_logits
        )

    def set_mask_fusion_strength(self, strength):
        if self.semantic_mask_adapter is not None:
            effective_strength = (
                float(strength) if self.mask_gate_mode == 'on' else 0.0
            )
            self.semantic_mask_adapter.set_fusion_strength(effective_strength)

    def set_valence_fusion_strength(self, strength):
        if self.mask_mode == 'semantic_v4':
            self.semantic_mask_adapter.set_valence_fusion_strength(strength)

    def set_mask_token_dropout(self, probability):
        if self.semantic_mask_adapter is not None and self.mask_mode == 'semantic_v3':
            self.semantic_mask_adapter.set_token_dropout(probability)

    def make_token_keep_mask(self, labels, labels_a=None, labels_b=None):
        if self.mask_mode != 'semantic_v3':
            return None
        return self.semantic_mask_adapter.make_keep_mask(
            labels, labels_a, labels_b
        )

    def forward(self, x, return_features=False, return_dict=False,
                token_keep_mask=None):
        feature_maps = self._adapt_feature_maps(self._forward_backbone(x))
        semantic_logits = None
        semantic_probabilities = None
        semantic_source_features = None
        semantic_region_features = None
        semantic_region_logits = None
        v3_output = None
        v4_output = None
        if self.semantic_mask_adapter is not None:
            semantic_source_features = feature_maps
            if self.mask_mode == 'semantic_v3':
                v3_output = self.semantic_mask_adapter(
                    feature_maps, keep_mask=token_keep_mask
                )
                feature_maps = v3_output['feature_maps']
                semantic_logits = v3_output['refined_logits']
                semantic_probabilities = v3_output['refined_probabilities']
            elif self.mask_mode == 'semantic_v4':
                v4_output = self.semantic_mask_adapter(feature_maps)
                feature_maps = v4_output['feature_maps']
                semantic_logits = v4_output['semantic_logits']
                semantic_probabilities = v4_output['semantic_probabilities']
                semantic_region_features = v4_output['region_features']
                semantic_region_logits = v4_output['region_logits']
            else:
                (
                    feature_maps,
                    semantic_logits,
                    semantic_probabilities,
                    semantic_region_features,
                    semantic_region_logits,
                ) = self.semantic_mask_adapter(feature_maps)
        output = self._classify_feature_maps(
            feature_maps, semantic_region_features, semantic_region_logits,
            token_output=(v3_output['token_output'] if v3_output else None),
            valence_output=(
                {
                    key: value for key, value in v4_output.items()
                    if key.startswith('valence_')
                } if v4_output else None
            ),
        )
        if return_dict:
            if self.semantic_mask_adapter is not None:
                output.update({
                    'semantic_mask_logits': semantic_logits,
                    'semantic_mask_probabilities': semantic_probabilities,
                    'semantic_source_feature_maps': semantic_source_features,
                })
                if v3_output is not None:
                    output.update({
                        'semantic_base_mask_logits': v3_output['base_logits'],
                        'semantic_base_mask_probabilities': v3_output[
                            'base_probabilities'
                        ],
                        'local_mask_logits': v3_output['local_logits'],
                        'refined_semantic_mask_logits': v3_output[
                            'refined_logits'
                        ],
                        'refined_semantic_mask_probabilities': v3_output[
                            'refined_probabilities'
                        ],
                        'mask_reconstruction': v3_output['reconstruction'],
                    })
            return output
        if return_features:
            return output['logits'], output['features']
        return output['logits'], output['scale_logits']

class DSFLossOptimized(nn.Module):
    """Stable class-center discriminative loss."""

    def __init__(self, num_classes, feature_dim, tau=2.0, momentum=0.9):
        super().__init__()
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.tau = tau
        self.momentum = momentum

        self.register_buffer(
            'centers', torch.randn(num_classes, feature_dim) * 0.1
        )
        self.register_buffer('sigmas', torch.ones(num_classes))
        self.register_buffer(
            'priors', torch.ones(num_classes) / num_classes
        )
        self.register_buffer('center_counts', torch.zeros(num_classes))

    def forward(self, features, labels):
        if features.ndim != 2 or features.size(1) != self.feature_dim:
            raise ValueError(
                f"expected features [B, {self.feature_dim}], "
                f"got {tuple(features.shape)}"
            )

        differences = features.unsqueeze(1) - self.centers.unsqueeze(0)
        variances = self.sigmas.clamp_min(1e-4).reshape(1, -1)
        distances = 0.5 * differences.square().sum(dim=2) / variances
        logits = self.priors.clamp_min(1e-8).log().unsqueeze(0)
        logits = logits - distances / self.tau
        loss = F.cross_entropy(logits, labels)

        if self.training:
            with torch.no_grad():
                for class_idx in range(self.num_classes):
                    mask = labels == class_idx
                    sample_count = int(mask.sum().item())
                    if sample_count == 0:
                        continue

                    class_features = features[mask]
                    new_center = class_features.mean(dim=0)
                    count = self.center_counts[class_idx].item()
                    adaptive_momentum = min(
                        self.momentum, count / (count + sample_count)
                    )
                    center = self.centers[class_idx]
                    center.mul_(adaptive_momentum).add_(
                        new_center, alpha=1.0 - adaptive_momentum
                    )
                    variance = (
                        class_features - center
                    ).square().sum(dim=1).mean().clamp_min(1e-4)
                    self.sigmas[class_idx].mul_(adaptive_momentum).add_(
                        variance, alpha=1.0 - adaptive_momentum
                    )
                    self.center_counts[class_idx] += sample_count

        return loss


def create_mfer_model(model_size='tiny', num_classes=7, **kwargs):
    if model_size in TIMM_MFER_MODELS:
        return TimmMFER(
            model_size=model_size,
            num_classes=num_classes,
            **kwargs,
        )
    if model_size == 'mobilenet_v3_small_baseline':
        return MobileNetV3SmallBaseline(num_classes=num_classes, **kwargs)
    if model_size == 'mobilenet_v3_small_mfer':
        return MobileNetV3SmallMFER(num_classes=num_classes, **kwargs)
    if model_size == 'mobilenet_v3_large_baseline':
        return MobileNetV3LargeBaseline(num_classes=num_classes, **kwargs)
    if model_size == 'mobilenet_v3_large_mfer':
        return MobileNetV3LargeMFER(num_classes=num_classes, **kwargs)
    return MFEROptimized(
        num_classes=num_classes,
        model_size=model_size,
        **kwargs,
    )


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable


if __name__ == '__main__':
    for size in ('tiny', 'small', 'base', 'deep_s', 'deep_b', 'deep_l'):
        model = create_mfer_model(
            model_size=size,
            num_classes=7,
            use_ds_attention=True,
            use_msc=True,
        )
        output, scale_outputs = model(torch.randn(2, 3, 224, 224))
        print(size, output.shape, [item.shape for item in scale_outputs])
