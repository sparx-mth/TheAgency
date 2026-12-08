"""CPU-only regression tests for publication gates and paired accounting."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mp3d_paper_report as report
from mp3d_paper_audit import metrics, unique
from sparx_agency.tasks.planning.objnav_benchmark_runtime.full_val_records import IntegrityError


def outcome(success, term='stop'):
    return dict(success=success, termination=term, spl=0.5 * success, soft_spl=0.2,
                distance_to_goal_m=None if term == 'agent_error' else 1., steps=10)


class TestPaperResults(unittest.TestCase):
    def test_pair_direction_and_denominator(self):
        a = dict(x=outcome(1), y=outcome(1), z=outcome(0, 'agent_error'))
        b = dict(x=outcome(1), y=outcome(0), z=outcome(0, 'step_limit'))
        result = report.paired(a, b)
        self.assertEqual((result['both'], result['first_only'], result['second_only'], result['neither']), (1, 1, 0, 1))
        self.assertAlmostEqual(result['delta_sr_pp'], 100 / 3)
        self.assertAlmostEqual(result['delta_spl'], 0.5 / 3)
        self.assertEqual(result['exact_mcnemar_p'], 1.0)
        self.assertEqual((metrics(a)['episodes'], metrics(a)['errors'], metrics(a)['n_dtg']), (3, 1, 2))
        with self.assertRaises(IntegrityError):
            report.paired(a, {'x': b['x'], 'y': b['y'], 'other': b['z']})

    def test_refuse_duplicate_foreign_and_non_stop_success(self):
        targets, table = {'s/1': 'chair', 's/2': 'bed'}, {}
        unique(table, 's/1', 'chair', outcome(1), targets)
        for eid, target, row in [('s/1', 'chair', outcome(1)), ('s/2', 'chair', outcome(0)),
                                 ('t/2', 'bed', outcome(0)), ('s/2', 'bed', outcome(1, 'step_limit'))]:
            with self.assertRaises(IntegrityError):
                unique(table, eid, target, row, targets)

    def test_partial_run_never_publishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(report, 'git', return_value=report.BRANCH), \
                 patch.object(report, 'read', side_effect=[{'targets': {}}, {}]), \
                 patch.object(report, 'historical', return_value={}), \
                 patch.object(report, 'verify', side_effect=[{}, IntegrityError('incomplete')]), \
                 patch.object(report, 'commit', side_effect=AssertionError('premature commit')):
                with self.assertRaisesRegex(IntegrityError, 'incomplete'):
                    report.publish(root)
            self.assertFalse((root / 'complete.json').exists())
