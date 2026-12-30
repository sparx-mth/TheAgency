"""Publication for this explicitly authorized experiment only; never stage runs/, checkpoints, or other worktrees."""
import csv
import os
import subprocess

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import read, require, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_runtime import MP3D

CODE = [*map(str, (MP3D/name for name in ('ascent_pair.py','ascent_pair_report.py','vlm_sequence_runtime.py',
        'ascent_loss698.py','ascent_loss698_results.py','ascent_loss698_publish.py','run_benchmark.sh'))),
        str(MP3D.parent/'tests/test_ascent_loss698.py'), 'CHANGELOG.md','LESSONS.md',
        'docs/progress/entries/058-mp3d-ascent-instance-closing.md']
BUNDLE = ('README.md','summary.json','episodes.csv','stage_counts.json','still_failed_ids.txt')


def receipts(root, files):
    result = {}
    for name in files:
        path = root / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root), f'unowned file: {path}')
        result[str(name)] = sha256_of(path)
    return result


def publish(repo, root, result, branch, base):
    def git(*args, **kwargs):
        return subprocess.check_output(['git', *args], cwd=repo, text=True, **kwargs).strip()

    plan, status = read(root/'trial.json'), read(root/'status.json')
    require(status['phase'] == 'validated' and status['scored'] == status['completed'] == 698 and
            status['pending'] == 0 and not status['error_ids'], 'not 698 validated episodes; refusing publication')
    summary = read(repo/result/'summary.json')
    files = [str(result/n) for n in BUNDLE]
    require(receipts(repo, CODE) == plan['code_receipts'] and receipts(repo, files) == status['bundle_receipts'],
            'code or results changed since validation')
    with (repo/result/'episodes.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    require([r['episode_id'] for r in rows] == plan['ids'] and len(set(plan['ids'])) == 698 and
            [r['episode_id'] for r in rows if r['success'] == '0'] == (repo/result/'still_failed_ids.txt').read_text().splitlines(),
            'final CSV/failure ID coverage mismatch')
    require(git('branch','--show-current') == branch and git('rev-parse','HEAD') == base and
            not git('diff','--cached','--name-only'), 'branch moved or index already occupied')
    allowed = set(CODE+files)
    require(set(git('ls-files','-mo','--exclude-standard').splitlines()) == allowed, 'unexpected worktree edits or missing artifacts')
    git('add','--',*sorted(allowed))
    require(set(git('diff','--cached','--name-only').splitlines()) == allowed, 'staging mismatch; refusing commit')
    git('diff','--cached','--check')
    m, d = summary['corrected'], summary['vs_weights_only_snapshot']
    msg = (f"- Score all 698 original paired losses on the instance-bound native ASCENT preset: {summary['successes']} successes, "
           f"{summary['failures']} failures, SR {m['SR']:.4f}, SPL {m['SPL']:.4f}, {m['target_stops_outside_zone']} out-of-zone target STOPs, "
           f"and {m['mean_steps']:.2f} mean steps.\n- Fix journal-before-manifest reporting without counting pending starts as failures.\n"
           f"- Freeze native weights and actual starts and publish all failure IDs; on the {d['matched']}-start weights-only cut "
           f"{d['gained']} were recovered and {d['lost']} regressed (net {d['net']:+d}).")
    git('commit','-m','fix(planning): verify and report the 698-episode ASCENT rerun','-m',msg)
    commit = git('rev-parse','HEAD')
    require(git('rev-parse','HEAD^') == base and not git('status','--porcelain'), 'unexpected post-commit state')
    status.update(phase='committed', commit=commit, branch=branch)
    save(root/'status.json', status)
    try:
        git('push','-u','origin',f'HEAD:refs/heads/{branch}', timeout=180,
            env=dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=20'))
        require(git('rev-parse','@{upstream}') == commit and not git('status','--porcelain'), 'unexpected post-push state')
    except Exception as exc:
        save(root/'status.json', dict(status, phase='push_failed', error=str(exc), git_status=git('status','-sb')))
        raise
    save(root/'status.json', dict(status, phase='pushed', git_status=git('status','-sb')))
    print(git('show','--stat','--format=%h %s','HEAD'), git('status','-sb'), sep='\n', flush=True)
