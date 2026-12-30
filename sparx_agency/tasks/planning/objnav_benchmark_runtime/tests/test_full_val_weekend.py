"""Failure-injection tests; no services, licensed scenes or campaign outputs are used."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from sparx_agency.tasks.planning.objnav_benchmark.logger import MetricsLogger
from sparx_agency.tasks.planning.objnav_benchmark.runner import run_benchmark
from sparx_agency.tasks.planning.objnav_benchmark.tests.corridor import CONFIG, GOALS, CorridorEnv, ScriptedAgent
from sparx_agency.tasks.planning.objnav_benchmark_runtime import durable_episode, full_val_records as rec
from sparx_agency.tasks.planning.objnav_benchmark_runtime import full_val_driver as driver
from sparx_agency.tasks.planning.objnav_benchmark_runtime.full_val_ramp import decision
from sparx_agency.tasks.planning.objnav_benchmark_runtime import full_val_weekend as queue
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import repair_tails


class TestWeekendValidation(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def interrupted_score(self, dataset):
        worker = self.root / ('scene/shard_0' if dataset == 'mp3d' else 'scene')

        def interrupted(row):
            if row.episode_id == 'e3':
                raise OSError('injected artifact failure')

        with MetricsLogger(worker, CONFIG) as logger, self.assertRaisesRegex(OSError, 'artifact failure'):
            run_benchmark(CorridorEnv(GOALS), ScriptedAgent(), logger=logger, before_commit=interrupted)
        journal = worker / 'episodes.jsonl'
        committed = journal.read_bytes()
        with journal.open('ab') as stream:
            stream.write(b'{"partial_third_episode":')
        repair_tails(self.root, pattern=rec.worker_pattern(dataset) + '/episodes.jsonl')
        self.assertEqual(journal.read_bytes(), committed)
        env, commits = CorridorEnv(GOALS), []
        with MetricsLogger(worker, CONFIG, resume=True) as logger:
            run_benchmark(env, ScriptedAgent(), logger=logger, before_commit=lambda r: commits.append(r.episode_id))
        self.assertEqual(env.resets, ['e3'])
        self.assertEqual(commits, ['e3'])
        self.assertEqual([json.loads(line)['episode_id'] for line in journal.read_text().splitlines()], list(GOALS))

    def test_mp3d_exact_resume(self):
        self.interrupted_score('mp3d')

    def test_hm3d_exact_resume(self):
        self.interrupted_score('hm3d')

    def test_inference_outage_keeps_artifacts_but_not_a_score(self):
        folder = self.root / 'recordings' / 'abc'
        folder.mkdir(parents=True)
        recorder = SimpleNamespace(episode_dir=folder, root=self.root, complete=lambda r: (folder / 'steps.jsonl').touch())
        event = {'kind': 'frontier_vlm', 'error': 'RuntimeError: LLM request failed after 2 tries: HTTP 500'}
        row = SimpleNamespace(episode_id='scene/000001', agent_error=None,
                              agent_info={'policy': {'exploration_fallback': {'failures': [event]}}})
        env = SimpleNamespace(evaluation_diagnostics=lambda: {'distance_to_goal_m': float('inf')})
        with self.assertRaisesRegex(RuntimeError, 'uncommitted episode'):
            durable_episode.finish_recording(recorder, env, row)
        attempts = list((self.root / 'failed_attempts').iterdir())
        self.assertEqual(len(attempts), 1)
        self.assertFalse(folder.exists())
        self.assertEqual(json.loads((attempts[0] / 'evaluation.json').read_text()),
                         {'episode_id': row.episode_id, 'distance_to_goal_m': None})
        event['error'] = 'ValueError: probability is not in range'
        self.assertIsNone(durable_episode.infrastructure_error(row))  # never reroll a bad answer

    def test_incomplete_fourth_mp3d_arm_cannot_start_hm3d(self):
        for obj, attr, value in ((queue.rt, '__file__', str(self.root / 'source/x.py')),
                                 (queue.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0)),
                                 (queue.subprocess, 'check_output', lambda *a, **k: 'pinned'),
                                 (queue, 'source_fingerprint', lambda path: 'fingerprint'),
                                 (queue.rt, 'manifest_sha256', lambda tag: tag), (rec, 'split_spec', lambda ds: {})):
            patch = mock.patch.object(obj, attr, value)
            patch.start()
            self.addCleanup(patch.stop)
        with mock.patch.object(queue, 'stage', side_effect=[{}, {}, {}, RuntimeError('unfinished')]) as stage:
            with self.assertRaisesRegex(RuntimeError, 'unfinished'):
                queue.run(self.root)
        self.assertEqual([call.args[2:4] for call in stage.call_args_list], [('mp3d', tag) for tag in rec.TAGS])
        self.assertFalse((self.root / 'complete.json').exists())
        self.assertFalse(json.loads((self.root / 'results.json').read_text())['complete'])

    def test_model_order_and_admission(self):
        from sparx_agency.tasks.planning.objnav_benchmark_runtime.workstation_4090 import PROFILES
        self.assertEqual(queue.rt.admission(24564, 8000, 16000, 49000, 24, 2, profile=PROFILES['mp3d']), 5)
        self.assertEqual(queue.rt.admission(24564, 8000, 16000, 49000, 24, 2, profile=PROFILES['hm3d']), 7)
        self.assertEqual(queue.rt.admission(24564, 16500, 7600, 49000, 24, 1, profile=PROFILES['hm3d']), 4)
        self.assertEqual(rec.ORDER, tuple((ds, tag) for ds in ('mp3d', 'hm3d') for tag in (
            'qwen2.5vl:7b', 'qwen3-vl:8b-instruct', 'gemma4:12b-it-qat', 'gemma4:26b-a4b-it-qat')))

    def test_ramp_requires_settled_samples_and_headroom(self):
        rows = [dict(workers=5, cpu_pct=35., gpu_util_pct=20.)] * 6
        def limit(samples=rows, current=5, available=38500, quota=40000):
            return decision(samples, current, 5, 2, 7500, available, quota, (24564, 11400, 12600), 24)[0]
        self.assertEqual(limit(), 6)
        self.assertEqual(limit(rows[:5]), 5)
        self.assertEqual(limit(available=22000), 5)
        self.assertEqual(limit(quota=9000), 5)
        self.assertEqual(limit(current=7, available=13000), 5)

    def test_refuse_foreign_history(self):
        ds, tag = rec.ORDER[0]
        out = self.root / rec.arm_name(ds, tag)
        out.mkdir()
        (out / 'campaign_summary.json').write_text('{"complete":true}')
        with self.assertRaisesRegex(rec.IntegrityError, 'unowned output'):
            queue.stage(self.root, Path('unused'), ds, tag, {}, {})

    def test_private_driver_requires_correct_versions_for_compute_and_render(self):
        for soname, stem in (('libnvidia-ml.so.1', 'libnvidia-ml'), ('libcuda.so.1', 'libcuda'),
                             ('libEGL_nvidia.so.0', 'libEGL_nvidia')):
            target = self.root / f'{stem}.so.580.1'
            target.touch()
            (self.root / soname).symlink_to(target.name)
        self.assertEqual(driver.matched_library(self.root, '580.1'), str(self.root))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            driver.matched_library(self.root, '580.2')

    def test_reboot_to_coherent_driver_does_not_require_an_old_package(self):
        src = self.root / 'source'
        src.mkdir()
        probe = SimpleNamespace(returncode=0, stdout='580.2\n', stderr='')
        with mock.patch.object(Path, 'cwd', return_value=src), mock.patch.object(Path, 'read_text', return_value='580.2'), \
             mock.patch.object(driver, 'smi', return_value=probe), mock.patch.object(queue, 'main', return_value=0), \
             mock.patch.object(driver, 'matched_library', side_effect=AssertionError('old driver consulted')), \
             mock.patch.dict(driver.os.environ, {'LD_LIBRARY_PATH': ''}), mock.patch.object(driver.sys, 'argv', []), \
             mock.patch.object(driver.sys, 'path', list(driver.sys.path)):
            self.assertEqual(driver.main(self.root, self.root / 'absent'), 0)
            probe.returncode, probe.stderr = 9, 'device unavailable'
            with self.assertRaisesRegex(RuntimeError, 'device unavailable'):
                driver.main(self.root, self.root / 'absent')
