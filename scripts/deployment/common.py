"""Reconstruct a seven-class student without loading a teacher or pretraining."""
import hashlib
import json
from pathlib import Path

import torch
from torchvision import transforms

from scripts.training.train_mfer_optimized import create_model_from_config, load_checkpoint

CLASS_NAMES = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
INPUT_SPEC = {
    'shape': ['batch', 3, 224, 224], 'color': 'RGB', 'dtype': 'float32',
    'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225],
    'input_requirement': 'Aligned/cropped face; face detection is not included.',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_student(checkpoint_path, config_path=None, device='cpu'):
    """Load trusted project checkpoints or exported student-only state bundles.

    Checkpoint-embedded construction args take precedence over run_config.json.
    Bare state dictionaries require an explicit configuration. No head is guessed.
    """
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = load_checkpoint(checkpoint_path, 'cpu')
    if not isinstance(checkpoint, dict):
        raise ValueError('expected a project checkpoint or student state dictionary')
    config = {}
    if config_path is not None:
        config.update(json.loads(Path(config_path).read_text(encoding='utf-8')))
    embedded = checkpoint.get('config', checkpoint.get('args', {}))
    if embedded:
        config.update(embedded if isinstance(embedded, dict) else vars(embedded))
    if 'model_size' not in config or 'use_msc' not in config:
        raise ValueError('architecture configuration is required; pass --config for bare weights')
    if int(config.get('num_classes', 7)) != 7:
        raise ValueError('this release supports the documented seven-class student')
    if checkpoint.get('class_names', CLASS_NAMES) != CLASS_NAMES:
        raise ValueError('checkpoint class order differs from the PostKD class order')
    config = dict(config)
    config['pretrained_backbone'] = 'none'
    model = create_model_from_config(config)
    if 'model_state_dict' in checkpoint:
        state = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state = checkpoint['state_dict']
    elif checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        state = checkpoint
    else:
        raise ValueError('checkpoint does not contain student model weights')
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).float().eval()
    return model, config


def preprocess():
    return transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(INPUT_SPEC['mean'], INPUT_SPEC['std']),
    ])


def load_torchscript(path, device='cpu'):
    """Use Python file I/O because native JIT paths can reject Windows Unicode."""
    with Path(path).open('rb') as handle:
        model = torch.jit.load(handle, map_location=device)
    return model.eval()


class StudentLogits(torch.nn.Module):
    """Tensor-only prediction interface for TorchScript and ONNX export."""
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, images):
        return self.student(images, return_dict=True)['logits']
