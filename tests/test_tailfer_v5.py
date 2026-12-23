import pytest
import torch

from scripts.training.train_mfer_distillation import (
    BalancedBCLHead,
    balanced_bcl_loss,
    effective_number_weights,
    hierarchy_targets,
    minority_feature_contrastive_loss,
    rebalanced_attention_consistency,
    rebalanced_smooth_targets,
    rsl_mixed_loss,
)
from scripts.training.train_mfer_optimized import create_model_from_config


def test_rsl_targets_are_normalized_and_tail_aware():
    labels = torch.tensor([0, 1, 2, 3])
    targets = rebalanced_smooth_targets(labels, [1000, 10, 20, 500], 0.1, 0.9999)
    assert torch.allclose(targets.sum(dim=1), torch.ones(4))
    # Less frequent off-diagonal classes receive more RSL mass.
    assert targets[0, 1] > targets[0, 3]
    assert torch.allclose(
        rsl_mixed_loss(torch.zeros(2, 4), labels[:2], labels[:2], labels[2:4],
                       lam=0.5, class_counts=[1000, 10, 20, 500], alpha=0.1),
        torch.tensor(1.3862944), atol=1e-4,
    )


def test_rac_weights_upweight_rare_cam_channels():
    weights = effective_number_weights([1000, 10, 20, 500], beta=0.9999)
    assert weights[1] > weights[0]
    maps = torch.zeros(2, 4, 3, 3)
    flipped = maps.clone()
    flipped[:, 1] = 1.0
    loss = rebalanced_attention_consistency(maps, flipped, [1000, 10, 20, 500])
    assert loss.item() > 0


def test_hierarchy_mapping_ignores_surprise_and_neutral_subtype():
    coarse, subtype = hierarchy_targets(torch.arange(7))
    assert coarse.tolist() == [2, 1, 1, 0, 1, 1, 2]
    assert subtype.tolist() == [-100, 0, 1, -100, 2, 3, -100]


def test_bcl_prototypes_and_projection_receive_gradients():
    head = BalancedBCLHead(16, projection_dim=8)
    features = torch.randn(8, 16, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    loss = balanced_bcl_loss(head(features), labels, head)
    loss.backward()
    assert torch.isfinite(loss)
    assert features.grad is not None
    assert any(parameter.grad is not None for parameter in head.parameters())
    assert torch.all(head.prototype_counts[:4] > 0)


def test_minority_contrastive_loss_uses_tail_anchors_and_gradients():
    features = torch.randn(8, 16, requires_grad=True)
    labels = torch.tensor([1, 1, 2, 2, 0, 3, 4, 6])
    loss = minority_feature_contrastive_loss(
        features, labels, temperature=0.1
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert features.grad is not None
    assert torch.count_nonzero(features.grad[:4]) > 0


@pytest.mark.parametrize('extra', [
    {},
    {'expert_mode': 'balpoe', 'expert_tau_list': [0.0, 0.5, 1.0]},
    {'hierarchy_mode': 'valence_negative'},
    {
        'expert_mode': 'balpoe',
        'expert_tau_list': [0.0, 0.5, 1.0],
        'hierarchy_mode': 'valence_negative',
        'rac_weight': 2.0,
    },
])
def test_tailfer_model_outputs_and_budget(extra):
    config = {
        'model_size': 'timm_starnet_s1',
        'num_classes': 7,
        'pretrained_backbone': 'none',
        'max_model_parameters': 5_000_000,
        'dropout': 0.3,
        'use_msc': True,
        'use_ds_attention': False,
        'mask_mode': 'none',
        **extra,
    }
    model = create_model_from_config(config).eval()
    assert sum(parameter.numel() for parameter in model.parameters()) <= 5_000_000
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224), return_dict=True)
    assert output['logits'].shape == (2, 7)
    assert len(output['scale_logits']) == 3
    if extra.get('expert_mode') == 'balpoe':
        assert len(output['expert_logits']) == 3
    if extra.get('hierarchy_mode') == 'valence_negative':
        assert output['hierarchy_coarse_logits'].shape == (2, 3)
        assert output['hierarchy_subtype_logits'].shape == (2, 4)
    if extra.get('rac_weight', 0) > 0:
        assert output['attention_maps'].shape[1] == 7


def test_tailfer_v5_checkpoint_rebuild_is_strict():
    config = {
        'model_size': 'timm_starnet_s1',
        'num_classes': 7,
        'pretrained_backbone': 'none',
        'max_model_parameters': 5_000_000,
        'dropout': 0.3,
        'use_msc': True,
        'use_ds_attention': False,
        'mask_mode': 'none',
        'rac_weight': 2.0,
        'expert_mode': 'balpoe',
        'expert_tau_list': [0.0, 0.5, 1.0],
        'hierarchy_mode': 'valence_negative',
    }
    model = create_model_from_config(config)
    rebuilt = create_model_from_config(config)
    rebuilt.load_state_dict(model.state_dict(), strict=True)
