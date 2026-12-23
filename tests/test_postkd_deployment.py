"""Cross-artifact prediction checks for both published student heads."""
import pytest
import torch
from PIL import Image

from scripts.deployment.common import CLASS_NAMES, StudentLogits, load_student
from scripts.deployment.export import export_student
from scripts.training.train_mfer_optimized import create_model_from_config


@pytest.mark.parametrize('use_msc', [True, False])
def test_student_weights_round_trip_without_teacher_or_pretraining(tmp_path, use_msc):
    config = {'model_size': 'timm_starnet_s1', 'pretrained_backbone': 'none',
              'use_ds_attention': False, 'use_msc': use_msc, 'num_classes': 7,
              'dropout': 0.3, 'mrffi_mode': 'none', 'mask_mode': 'none'}
    torch.manual_seed(42)
    original = create_model_from_config(config).float().eval()
    source = tmp_path / 'source.pth'
    saved_config = dict(config, pretrained_backbone='imagenet')
    torch.save({'model_state_dict': original.state_dict(), 'args': saved_config}, source)
    exported = tmp_path / 'student.pt'
    metadata = export_student(source, exported, format='state_dict')
    restored, actual_config = load_student(exported)
    sample = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        expected = StudentLogits(original)(sample)
        actual = StudentLogits(restored)(sample)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert expected.shape == (2, 7)
    assert actual_config['pretrained_backbone'] == 'none'
    assert metadata['class_names'] == CLASS_NAMES
    assert metadata['teacher_required'] is False
    assert metadata['verification']['max_abs_logit_difference'] == 0
    bundle = torch.load(exported, map_location='cpu', weights_only=False)
    assert not any(key in bundle for key in ['optimizer_state_dict', 'teacher_state_dict'])


def test_bare_weights_do_not_guess_the_classifier(tmp_path):
    path = tmp_path / 'bare.pth'
    torch.save({'weight': torch.zeros(7, 192)}, path)
    with pytest.raises(ValueError, match='architecture configuration'):
        load_student(path)


@pytest.mark.parametrize('use_msc', [False, True])
def test_torchscript_unicode_directory_batches_image_and_prediction_without_download(tmp_path, monkeypatch, use_msc):
    import socket
    import sys
    import json

    from scripts.deployment.predict import main as predict_main

    def reject_network(*_args, **_kwargs):
        raise AssertionError('student export must not access the network')

    monkeypatch.setattr(socket.socket, 'connect', reject_network)
    torch.set_num_threads(2)
    tmp_path = tmp_path / 'exports_é'
    tmp_path.mkdir()
    config = {'model_size': 'timm_starnet_s1', 'pretrained_backbone': 'none',
              'use_ds_attention': False, 'use_msc': use_msc, 'num_classes': 7,
              'dropout': 0.3, 'mrffi_mode': 'none', 'mask_mode': 'none'}
    original = create_model_from_config(config).eval()
    source = tmp_path / 'untrained_fixture.pth'
    torch.save({'model_state_dict': original.state_dict(), 'args': config}, source)
    image_path = tmp_path / 'synthetic_input.png'
    Image.new('RGB', (100, 100), (100, 50, 20)).save(image_path)
    target = tmp_path / 'student_é.ts'
    metadata = export_student(source, target, format='torchscript', verify_image=image_path)
    assert metadata['verification']['batch_sizes'] == [1, 2]
    assert len(metadata['verification']['checks']) == 3
    assert metadata['verification']['aligned_face_image_sha256']
    assert target.is_file()
    prediction_path = tmp_path / 'predictions_é.json'
    monkeypatch.setattr(sys, 'argv', ['predict', '--checkpoint', str(target), '--format', 'torchscript',
                                    '--image', str(image_path), '--output', str(prediction_path)])
    predict_main()
    prediction = json.loads(prediction_path.read_text(encoding='utf-8'))[0]
    assert prediction['expression'] in CLASS_NAMES
    assert sum(prediction['probabilities'].values()) == pytest.approx(1, abs=1e-6)
    with pytest.raises(FileExistsError):
        export_student(source, target)
