"""Runner safety and protocol checks on disposable files; no training or GPU."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('rafdb_runner', ROOT / 'tools/run_rafdb_experiments.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RAFRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / 'configs').mkdir()
        shutil.copy2(ROOT / 'configs/rafdb_experiments.json', self.root / 'configs/rafdb_experiments.json')
        runner.write_json(self.root / 'reports/rafdb_split_manifest.json', {'test_fixture_only': True})

    def plan(self, *flags):
        return runner.build_plan(runner.make_parser().parse_args(flags), self.root)

    def save_training(self, run, status='completed'):
        directory = Path(run['output_dir'])
        directory.mkdir(parents=True, exist_ok=True)
        runner.write_json(directory / 'run_config.json', run['options'])
        (directory / 'best_model.pth').write_bytes(b'unit-test best checkpoint; not a model')
        (directory / 'last_model.pth').write_bytes(b'unit-test last checkpoint; not a model')
        runner.write_json(directory / 'training_status.json', {
            'status': status, 'requested_epochs': run['options']['epochs'],
            'completed_epochs': run['options']['epochs'] if status == 'completed' else 1,
            'last_checkpoint_sha256': runner.sha256(directory / 'last_model.pth'),
            'best_checkpoint_sha256': runner.sha256(directory / 'best_model.pth')})
        for filename in ('data_split.json', 'best_metrics.json', 'training_history.json'):
            runner.write_json(directory / filename, {'unit_test_fixture_only': True})
        (directory / 'epoch_metrics.csv').write_text('epoch,loss\n1,1.0\n', encoding='utf-8')

    def fake_stage(self, run):
        def execute(command, directory, environment, stage, manifest):
            if stage == 'training':
                self.save_training(run)
                return
            digest = runner.sha256(directory / 'best_model.pth')
            if stage in ('state_dict', 'torchscript'):
                names = runner.STAGE_FILES[stage]
                (directory / names[0]).parent.mkdir(parents=True, exist_ok=True)
                (directory / names[0]).write_bytes(b'unit-test export only')
                runner.write_json(directory / names[1], {'source_checkpoint_sha256': digest,
                                  'export_sha256': runner.sha256(directory / names[0])})
            elif stage == 'benchmark':
                runner.write_json(directory / 'export/benchmark.json', {'source_checkpoint_sha256': digest})
            elif stage == 'evaluate' and run['options']['epochs'] == 180:
                # Synthetic unit-test predictions, never written to the project.
                rows = ['sample_id,true_label,predicted_label']
                rows.extend(f'test_{index:04d}_aligned.jpg,{index % 7},{index % 7}' for index in range(3068))
                (directory / 'official_test_predictions.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
                runner.write_json(directory / 'official_test_metrics.json', {
                    'checkpoint_sha256': digest, 'samples': 3068, 'tta': False,
                    'metrics': {'accuracy': 100., 'mean_class_acc': 100., 'macro_f1': 100.}})
            else:
                raise AssertionError('smoke must not evaluate official test')
        return execute

    def test_default_preview_never_allocates_or_writes(self):
        plan = self.plan()
        with patch.object(runner, 'build_plan', return_value=plan), \
                patch.object(runner, 'execute_plan') as execute, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main([]), 0)
        execute.assert_not_called()
        self.assertFalse(plan['experiment_root'].exists())

    def test_core_and_ablation_reuse_fixed_seed_and_budget(self):
        core, ablation = self.plan(), self.plan('--suite', 'ablation')
        self.assertEqual(len(core['runs']), 6)
        self.assertEqual(len(ablation['runs']), 12)
        self.assertEqual(core['experiment_root'], ablation['experiment_root'])
        self.assertEqual({run['seed'] for run in core['runs']}, {42, 2026, 3407})
        self.assertEqual([run['plan_sha256'] for run in core['runs']],
                         [run['plan_sha256'] for run in ablation['runs'][:6]])
        for run in ablation['runs']:
            self.assertEqual(run['options']['epochs'], 180)
            self.assertEqual(run['options']['patience'], 181)
            self.assertEqual(run['options']['split_seed'], 42)
            self.assertEqual(run['options']['aux_loss_weight'], 0.0)
            self.assertEqual(run['options']['selection_accuracy_floor'], 0.0)
            self.assertIn('--split-manifest-sha256', run['command'])

    def test_msc_ablation_only_redistributes_fixed_kd_weight(self):
        recipes = runner.read_json(self.root / 'configs/rafdb_experiments.json')['recipes']
        final, full = recipes['msc_final_kd']['overrides'], recipes['msc_full_kd']['overrides']
        changed = {key for key in final if final[key] != full[key]}
        self.assertEqual(changed, {'logit_kd_weight', 'branch_kd_weight'})
        for config in (final, full):
            self.assertAlmostEqual(config['logit_kd_weight'] + config['branch_kd_weight'], .6)

    def test_ce_and_kd_keep_all_non_objective_options_equal(self):
        plan = self.plan()
        ce, kd = plan['runs'][0]['options'], plan['runs'][3]['options']
        exempt = runner.LOCATION_KEYS | {'teacher_mode', 'teacher_min_accuracy', 'hard_label_weight', 'logit_kd_weight'}
        self.assertEqual({k: v for k, v in ce.items() if k not in exempt},
                         {k: v for k, v in kd.items() if k not in exempt})

    def test_smoke_separate_and_optional_dkd_adds_three_formal_runs(self):
        smoke, formal = self.plan('--smoke'), self.plan('--include-dkd')
        self.assertEqual(len(smoke['runs']), 2)
        self.assertEqual(len(formal['runs']), 9)
        self.assertNotEqual(smoke['experiment_root'], formal['experiment_root'])
        self.assertEqual(smoke['manifest']['official_test'], 'not_evaluated_in_smoke')
        self.assertEqual({run['options']['epochs'] for run in smoke['runs']}, {2})
        self.assertEqual({run['options']['freeze_backbone_epochs'] for run in smoke['runs']}, {1})

    def test_external_output_and_invalid_batch_are_rejected(self):
        with self.assertRaises(ValueError):
            self.plan('--experiment-root', '../escape')
        with self.assertRaises(ValueError):
            self.plan('--batch-size', '0')

    def test_missing_resources_stop_before_execution(self):
        plan = self.plan()
        with patch.object(runner, 'build_plan', return_value=plan), \
                patch.object(runner, 'execute_plan') as execute, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                runner.main(['--execute'])
        self.assertEqual(raised.exception.code, 2)
        execute.assert_not_called()

    def test_nonempty_unmanaged_run_is_preserved(self):
        run = self.plan('--smoke')['runs'][0]
        directory = Path(run['output_dir'])
        directory.mkdir(parents=True)
        keep = directory / 'keep.txt'
        keep.write_text('do not overwrite')
        with self.assertRaises(FileExistsError):
            runner.run_one(run, 'smoke', True, 'unit-test-suite')
        self.assertEqual(keep.read_text(), 'do not overwrite')

    def test_smoke_finishes_exports_and_resume_skips_training(self):
        run = self.plan('--smoke')['runs'][0]
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(run)) as execute:
            runner.run_one(run, 'smoke', False, 'unit-test-suite')
        self.assertEqual([call.args[3] for call in execute.call_args_list], ['training', 'state_dict', 'torchscript'])
        with patch.object(runner, 'execute_command') as execute:
            runner.run_one(run, 'smoke', True, 'unit-test-suite')
        execute.assert_not_called()
        manifest = runner.read_json(Path(run['output_dir']) / 'run_manifest.json')
        self.assertEqual(manifest['status'], 'completed')
        self.assertNotIn('official_test_metrics.json', manifest['artifacts'])

    def test_changed_export_or_configuration_cannot_be_skipped(self):
        run = self.plan('--smoke')['runs'][0]
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(run)):
            runner.run_one(run, 'smoke', False, 'unit-test-suite')
        (Path(run['output_dir']) / 'export/student.ts').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'artifact missing or changed'):
            runner.run_one(run, 'smoke', True, 'unit-test-suite')

    def test_formal_stages_follow_training_and_skip_verified_completed_evaluation(self):
        run = self.plan()['runs'][0]
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(run)) as execute:
            runner.run_one(run, 'formal', False, 'unit-test-suite')
        self.assertEqual([call.args[3] for call in execute.call_args_list],
                         ['training', 'evaluate', 'state_dict', 'torchscript', 'benchmark'])
        with patch.object(runner, 'execute_command') as execute:
            runner.run_one(run, 'formal', True, 'unit-test-suite')
        execute.assert_not_called()
        manifest = runner.read_json(Path(run['output_dir']) / 'run_manifest.json')
        self.assertIn('official_test_predictions.csv', manifest['artifacts'])

    def test_success_exit_does_not_override_health_stop(self):
        run = self.plan()['runs'][0]
        def fake_training(command, directory, environment, stage, manifest):
            self.save_training(run, status='health_stopped')
        with patch.object(runner, 'execute_command', side_effect=fake_training) as execute:
            with self.assertRaisesRegex(ValueError, 'not complete'):
                runner.run_one(run, 'formal', False, 'unit-test-suite')
        self.assertEqual(len(execute.call_args_list), 1)
        self.assertFalse((Path(run['output_dir']) / 'official_test_metrics.json').exists())

    def test_incomplete_epoch_budget_and_checkpoint_tamper_are_rejected(self):
        run = self.plan()['runs'][0]
        self.save_training(run, 'early_stopped')
        with self.assertRaisesRegex(ValueError, 'all planned epochs'):
            runner.checked_training_status(run)
        self.save_training(run)
        (Path(run['output_dir']) / 'best_model.pth').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            runner.checked_training_status(run)

    def test_interrupted_training_resumes_verified_last_checkpoint(self):
        run = self.plan('--smoke')['runs'][0]
        def fail(command, directory, environment, stage, manifest):
            self.save_training(run, status='interrupted')
            raise RuntimeError('simulated interrupted child')
        with patch.object(runner, 'execute_command', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'simulated'):
                runner.run_one(run, 'smoke', False, 'unit-test-suite')
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(run)) as execute:
            runner.run_one(run, 'smoke', True, 'unit-test-suite')
        self.assertIn('--resume', execute.call_args_list[0].args[0])

    def test_zero_epoch_failure_is_preserved_then_only_that_run_restarts(self):
        plan = self.plan('--smoke')
        completed, failed = plan['runs']
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(completed)):
            runner.run_one(completed, 'smoke', False, 'unit-test-suite')
        complete_directory = Path(completed['output_dir'])
        completed_before = {path.relative_to(complete_directory).as_posix(): path.read_bytes()
                            for path in complete_directory.rglob('*') if path.is_file()}
        def initial_failure(command, directory, environment, stage, manifest):
            runner.write_json(directory / 'run_config.json', failed['options'])
            runner.write_json(directory / 'training_status.json', {
                'status': 'failed', 'requested_epochs': failed['options']['epochs'], 'completed_epochs': 0,
                'error': 'CUDA OOM before the first completed epoch'})
            (directory / 'logs').mkdir()
            (directory / 'logs/training_01.log').write_text('first attempt OOM', encoding='utf-8')
            manifest['commands'].append({'stage': 'training', 'log': 'logs/training_01.log'})
            raise RuntimeError('initial OOM')
        with patch.object(runner, 'execute_command', side_effect=initial_failure):
            with self.assertRaisesRegex(RuntimeError, 'initial OOM'):
                runner.run_one(failed, 'smoke', False, 'unit-test-suite')
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(failed)) as execute:
            runner.run_one(failed, 'smoke', True, 'unit-test-suite')
        self.assertNotIn('--resume', execute.call_args_list[0].args[0])
        recovered = list((Path(failed['output_dir']) / 'recovery').glob('zero_epoch_*'))
        self.assertEqual(len(recovered), 1)
        self.assertEqual((recovered[0] / 'logs/training_01.log').read_text(encoding='utf-8'), 'first attempt OOM')
        self.assertEqual(runner.read_json(recovered[0] / 'training_status.json')['completed_epochs'], 0)
        self.assertEqual(runner.read_json(recovered[0] / 'run_config.json'), failed['options'])
        self.assertEqual(completed_before,
                         {path.relative_to(complete_directory).as_posix(): path.read_bytes()
                          for path in complete_directory.rglob('*') if path.is_file()})

    def test_zero_epoch_status_cannot_discard_an_existing_checkpoint(self):
        run = self.plan('--smoke')['runs'][0]
        def initial_failure(command, directory, environment, stage, manifest):
            runner.write_json(directory / 'run_config.json', run['options'])
            runner.write_json(directory / 'training_status.json', {
                'status': 'interrupted', 'requested_epochs': run['options']['epochs'], 'completed_epochs': 0})
            (directory / 'last_model.pth').write_bytes(b'potentially recoverable checkpoint')
            raise RuntimeError('status interrupted before checksum was committed')
        with patch.object(runner, 'execute_command', side_effect=initial_failure):
            with self.assertRaises(RuntimeError):
                runner.run_one(run, 'smoke', False, 'unit-test-suite')
        with patch.object(runner, 'execute_command') as execute:
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                runner.run_one(run, 'smoke', True, 'unit-test-suite')
        execute.assert_not_called()
        directory = Path(run['output_dir'])
        self.assertEqual((directory / 'last_model.pth').read_bytes(), b'potentially recoverable checkpoint')
        self.assertFalse((directory / 'recovery').exists())

    def test_training_figure_and_metric_sources_are_fingerprinted(self):
        run = self.plan('--smoke')['runs'][0]
        with patch.object(runner, 'execute_command', side_effect=self.fake_stage(run)):
            runner.run_one(run, 'smoke', False, 'unit-test-suite')
        directory = Path(run['output_dir'])
        manifest = runner.read_json(directory / 'run_manifest.json')
        for filename in ('data_split.json', 'best_metrics.json', 'training_history.json', 'epoch_metrics.csv'):
            with self.subTest(filename=filename):
                self.assertIn(filename, manifest['artifacts'])
                path = directory / filename
                previous = path.read_bytes()
                path.write_bytes(b'changed metric or plot source')
                with self.assertRaisesRegex(ValueError, 'artifact missing or changed'):
                    runner.run_one(run, 'smoke', True, 'unit-test-suite')
                path.write_bytes(previous)

    def test_uncommitted_truncated_benchmark_is_preserved_and_only_benchmark_retries(self):
        run = self.plan()['runs'][0]
        valid_stage = self.fake_stage(run)
        def broken_benchmark(command, directory, environment, stage, manifest):
            if stage == 'benchmark':
                (directory / 'export/benchmark.json').write_text('{incomplete', encoding='utf-8')
                raise RuntimeError('benchmark interrupted during its write')
            valid_stage(command, directory, environment, stage, manifest)
        with patch.object(runner, 'execute_command', side_effect=broken_benchmark):
            with self.assertRaisesRegex(RuntimeError, 'benchmark interrupted'):
                runner.run_one(run, 'formal', False, 'unit-test-suite')
        with patch.object(runner, 'execute_command', side_effect=valid_stage) as execute:
            runner.run_one(run, 'formal', True, 'unit-test-suite')
        self.assertEqual([call.args[3] for call in execute.call_args_list], ['benchmark'])
        saved = list((Path(run['output_dir']) / 'recovery').glob('benchmark_*/benchmark.json'))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].read_text(encoding='utf-8'), '{incomplete')

    def test_uncommitted_bad_export_metadata_is_preserved_and_export_retries(self):
        run = self.plan('--smoke')['runs'][0]
        valid_stage = self.fake_stage(run)
        def broken_export(command, directory, environment, stage, manifest):
            valid_stage(command, directory, environment, stage, manifest)
            if stage == 'state_dict':
                (directory / 'export/student_state.pth.json').write_text('{partial', encoding='utf-8')
                raise RuntimeError('export interrupted during its metadata write')
        with patch.object(runner, 'execute_command', side_effect=broken_export):
            with self.assertRaisesRegex(RuntimeError, 'export interrupted'):
                runner.run_one(run, 'smoke', False, 'unit-test-suite')
        with patch.object(runner, 'execute_command', side_effect=valid_stage) as execute:
            runner.run_one(run, 'smoke', True, 'unit-test-suite')
        self.assertEqual([call.args[3] for call in execute.call_args_list], ['state_dict', 'torchscript'])
        saved = list((Path(run['output_dir']) / 'recovery').glob('state_dict_*/student_state.pth.json'))
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0].read_text(encoding='utf-8'), '{partial')
        self.assertEqual((saved[0].parent / 'student_state.pth').read_bytes(), b'unit-test export only')

    def test_core_can_extend_to_ablation_without_changing_old_plan(self):
        core, ablation = self.plan(), self.plan('--suite', 'ablation')
        fake_torch = SimpleNamespace(__version__='test', version=SimpleNamespace(cuda='test'),
                                     cuda=SimpleNamespace(get_device_name=lambda _: 'unit-test'))
        args = runner.make_parser().parse_args(['--execute'])
        with patch.object(runner, 'full_preflight'), patch.object(runner, 'require_gpu'), \
                patch.object(runner, 'input_fingerprint', return_value={'sha256': 'test', 'files': {}}), \
                patch.object(runner, 'run_one') as one, patch.object(runner.subprocess, 'run') as subcommand, \
                patch.object(runner.platform, 'platform', return_value='unit-test'), \
                patch.dict(sys.modules, {'torch': fake_torch, 'torchvision': SimpleNamespace(__version__='test'),
                                         'timm': SimpleNamespace(__version__='test')}), \
                patch.dict(runner.os.environ, clear=False), contextlib.redirect_stdout(io.StringIO()):
            runner.execute_plan(core, args)
            self.assertEqual(one.call_count, 6)
            args.resume_existing = True
            runner.execute_plan(ablation, args)
            self.assertEqual(one.call_count, 18)
            self.assertEqual([Path(call.args[0][1]).name for call in subcommand.call_args_list],
                             ['collect_rafdb_results.py',
                              'collect_rafdb_results.py'])
        final = runner.read_json(core['experiment_root'] / 'suite_manifest.json')
        self.assertEqual(len(final['runs']), 12)
        self.assertTrue(final['extended_at'])


if __name__ == '__main__':
    unittest.main()
