import csv
import subprocess
from copy import deepcopy
from unittest import TestCase

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import soft_commitment_hard64 as study


def test_snapshot_includes_new_and_dirty_source_not_an_ignored_nested_venv(tmp_path):
    repo, dest = tmp_path/'repo', tmp_path/'frozen'
    pkg = repo/'sparx_agency'
    pkg.mkdir(parents=True)
    (repo/'.gitignore').write_text('venv/\n')
    (pkg/'policy.py').write_text('original = True\n')
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()
    git('init', '-q')
    git('add', '.')
    git('-c', 'user.name=fixture', '-c', 'user.email=test@invalid', 'commit', '-qm', 'fixture')
    (pkg/'policy.py').write_text('original = False\n')
    (pkg/'new.py').write_text('new = True\n')
    (pkg/'venv').mkdir()
    (pkg/'venv/vendor.py').write_text('ignored = True\n')
    study.freeze_working_python(repo, dest, git('rev-parse', 'HEAD'))
    assert (dest/'sparx_agency/policy.py').read_bytes() == (pkg/'policy.py').read_bytes()
    assert (dest/'sparx_agency/new.py').read_bytes() == (pkg/'new.py').read_bytes()
    assert not (dest/'sparx_agency/venv').exists()


def test_portable_cohort_is_the_original_64_not_a_new_draw():
    with (study.REPO/study.REFERENCE).open() as f:
        ids = [r['episode_id'] for r in csv.DictReader(f)]
    assert ids == study.hard_selection() and len(set(ids)) == 64


def test_failed_stops_do_not_include_errors_or_timeouts():
    rows = [dict(SR=int(i == 0), SPL=.5 if i == 0 else 0., steps=10, vlm_calls=3, vlm_failures=0, mid_route=i,
                 termination=k) for i, k in enumerate(('stop', 'stop', 'step_limit', 'agent_error'))]
    assert study.totals(rows) == ['1/4 (25.00%)', '0.1250', '10.00', 12, 6, 1, 1, 1, 0]
    rows[-1]['termination'] = 'truncated'
    with TestCase().assertRaisesRegex(ValueError, 'unclassified'):
        study.totals(rows)


def test_only_the_frozen_treatment_fields_are_exempt_from_pairing():
    policy = dict(frontier_search={'lifecycle': {'mode': 'anchor'}}, adaptation={'frontier_lifecycle': {'mode': 'anchor'}})
    control = dict(method=deepcopy(policy), policy=deepcopy(policy))
    soft: dict = deepcopy(control)
    for owner in soft.values():
        for block in (owner['frontier_search']['lifecycle'], owner['adaptation']['frontier_lifecycle']):
            block.update(study.SOFT_FIELDS)
    soft['source_sha256'] = 'soft'
    assert study.comparable(deepcopy(soft), 'soft', 'soft') == control
    soft['method']['adaptation']['frontier_lifecycle']['challenge_margin'] = .01
    with TestCase().assertRaisesRegex(ValueError, 'configuration changed'):
        study.comparable(soft, 'soft', 'soft')



