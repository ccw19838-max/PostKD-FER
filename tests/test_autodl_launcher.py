"""CPU-only preparation checks; no training, real dataset, or network required."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('postkd_autodl_launcher', ROOT / 'tools' / 'launch_autodl.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
from scripts.models.offline_weights import starnet_pretrained_overlay


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shutil.copytree(ROOT / 'configs', self.root / 'configs')

    def plan(self, *arguments):
        return launcher.build_plan(launcher.make_parser().parse_args(arguments), self.root)

    def prepare_minimum_ce(self):
        for relative in ('assets/starnet_s1.in1k/model.safetensors',
                         'data/RAF-DB/EmoLabel/list_patition_label.txt'):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'placeholder for path-only tests')
        (self.root / 'data/RAF-DB/Image/aligned').mkdir(parents=True)

    def test_default_is_preview_and_creates_no_experiment(self):
        self.assertFalse(launcher.make_parser().parse_args([]).execute)
        plan = self.plan()
        with patch.object(launcher, 'build_plan', return_value=plan), \
                patch.object(launcher.subprocess, 'run') as run, \
                patch.object(launcher, 'require_gpu') as gpu, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main([]), 0)
        run.assert_not_called()
        gpu.assert_not_called()
        self.assertFalse(Path(plan['output_dir']).exists())

    def test_ce_does_not_require_teacher(self):
        self.prepare_minimum_ce()
        plan = self.plan('--recipe', 'rafdb_gap_ce')
        self.assertEqual(launcher.resource_errors(plan), [])
        self.assertNotIn('--poster-root', plan['command'])
        self.assertEqual(plan['options']['teacher_mode'], 'none')
        self.assertTrue(launcher.resource_errors(self.plan('--recipe', 'rafdb_gap')))

    def test_pair_preserves_all_non_distillation_hyperparameters(self):
        kd = json.loads((ROOT / 'configs/postkd_gap_rafdb.json').read_text(encoding='utf-8'))['trainer_args']
        ce = json.loads((ROOT / 'configs/postkd_gap_ce_rafdb.json').read_text(encoding='utf-8'))['trainer_args']
        permitted = {'teacher_mode', 'teacher_min_accuracy', 'hard_label_weight', 'logit_kd_weight'}
        differences = {key for key in set(kd) | set(ce) if kd.get(key) != ce.get(key)}
        self.assertEqual(differences, permitted)
        self.assertEqual(ce['hard_label_weight'], 1.0)
        self.assertEqual(ce['logit_kd_weight'], 0.0)

    def test_missing_assets_block_explicit_execution(self):
        plan = self.plan()
        with patch.object(launcher, 'build_plan', return_value=plan), \
                patch.object(launcher.subprocess, 'run') as run, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                launcher.main(['--execute'])
        self.assertEqual(raised.exception.code, 2)
        run.assert_not_called()

    def test_nonempty_output_requires_explicit_resume(self):
        plan = self.plan()
        output = Path(plan['output_dir'])
        output.mkdir(parents=True)
        (output / 'valuable.txt').write_text('keep', encoding='utf-8')
        self.assertIn('nonempty', ' '.join(launcher.output_errors(plan)))
        self.assertEqual((output / 'valuable.txt').read_text(encoding='utf-8'), 'keep')

    def test_resume_checks_checkpoint_location_and_recipe(self):
        plan = self.plan()
        output = Path(plan['output_dir'])
        output.mkdir(parents=True)
        checkpoint = output / 'last_model.pth'
        checkpoint.write_bytes(b'path test only')
        config = dict(plan['options'])
        (output / 'run_config.json').write_text(json.dumps(config), encoding='utf-8')
        resumed = self.plan('--resume', str(checkpoint))
        self.assertEqual(launcher.output_errors(resumed), [])
        changed = self.plan('--resume', str(checkpoint), '--batch-size', '32')
        self.assertIn('batch_size', ' '.join(launcher.output_errors(changed)))
        moved = self.plan('--resume', 'elsewhere/last_model.pth')
        self.assertIn('must belong', ' '.join(launcher.output_errors(moved)))

    def test_all_relative_paths_are_rooted_at_bundle(self):
        plan = self.plan('--output-dir', 'experiments/my_run')
        self.assertEqual(Path(plan['output_dir']), self.root / 'experiments/my_run')
        self.assertEqual(plan['environment']['CUDA_VISIBLE_DEVICES'], '0')
        self.assertEqual(plan['environment']['HF_HUB_OFFLINE'], '1')
        self.assertEqual(Path(plan['options']['data_dir']), self.root / 'data/RAF-DB')

    def test_local_overlay_fails_closed_before_network(self):
        with self.assertRaises(FileNotFoundError):
            starnet_pretrained_overlay('starnet_s1.in1k', 'imagenet', {})
        path = self.root / 'model.safetensors'
        path.write_bytes(b'path test only')
        overlay = starnet_pretrained_overlay('starnet_s1.in1k', 'imagenet',
                                              {'POSTKD_STARNET_WEIGHTS': str(path)})
        self.assertEqual(overlay['file'], str(path.resolve()))
        self.assertEqual(overlay['url'], '')
        self.assertIsNone(overlay['hf_hub_id'])
        self.assertIsNone(starnet_pretrained_overlay('starnet_s1.in1k', 'none', {}))


@unittest.skipUnless(os.environ.get('POSTKD_RUN_TORCH_TESTS') == '1',
                     'Set POSTKD_RUN_TORCH_TESTS=1 in the prepared CPU runtime')
class TorchPreparationTests(unittest.TestCase):
    def test_student_initialization_is_independent_of_teacher_rng(self):
        import torch
        from types import SimpleNamespace
        from scripts.training.train_mfer_distillation import build_student_for_run
        torch.set_num_threads(2)
        args = SimpleNamespace(seed=42, deterministic=True, model_size='timm_starnet_s1',
                               pretrained_backbone='none', use_ds_attention=False,
                               use_msc=False, num_classes=7, dropout=0.3,
                               mrffi_mode='none', mask_mode='none')
        ce = build_student_for_run(args, torch.device('cpu'))
        torch.randn(10000)  # Simulate teacher construction consuming RNG.
        kd = build_student_for_run(args, torch.device('cpu'))
        for key, value in ce.state_dict().items():
            torch.testing.assert_close(value, kd.state_dict()[key], rtol=0, atol=0)

    def test_timm_loads_local_safetensors_with_network_disabled(self):
        import torch
        import timm
        from safetensors.torch import save_file
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.safetensors'
            source = timm.create_model('starnet_s1.in1k', pretrained=False)
            save_file({key: value.contiguous() for key, value in source.state_dict().items()}, str(path))
            overlay = starnet_pretrained_overlay('starnet_s1.in1k', 'imagenet',
                                                 {'POSTKD_STARNET_WEIGHTS': str(path)})
            with patch('socket.socket.connect', side_effect=AssertionError('network is forbidden')):
                restored = timm.create_model('starnet_s1.in1k', pretrained=True,
                                             pretrained_cfg_overlay=overlay)
            for key, value in source.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
