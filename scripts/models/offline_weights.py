"""Resolve prepared StarNet weights without importing PyTorch or downloading."""
import os
from pathlib import Path


def starnet_pretrained_overlay(model_name, pretrained_backbone, environ=None):
    """Return timm's local-file override; fail before any Hub access."""
    if model_name != 'starnet_s1.in1k' or pretrained_backbone != 'imagenet':
        return None
    environ = os.environ if environ is None else environ
    value = environ.get('POSTKD_STARNET_WEIGHTS')
    if not value:
        raise FileNotFoundError(
            'Set POSTKD_STARNET_WEIGHTS to the prepared local '
            'starnet_s1.in1k/model.safetensors file. Automatic downloading is disabled.'
        )
    path = Path(value).expanduser().resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'prepared StarNet weights missing or empty: {path}')
    if path.suffix != '.safetensors':
        raise ValueError('POSTKD_STARNET_WEIGHTS must name a .safetensors file')
    # timm 1.0.28 resolves the file before the URL/Hub. Explicitly clear both
    # remote sources so even a changed upstream configuration cannot fetch them.
    return {'file': str(path), 'url': '', 'hf_hub_id': None, 'source': ''}
