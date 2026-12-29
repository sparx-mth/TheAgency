"""One narrowly attested recorder repair; never waive a policy, scoring, or data difference."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_pair_report import digest, read, require, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.gt_yolo_diagnostics import recording
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint

ORIGINAL = '60955473d00b0d33e600b7c3ad1719a91bad35be'
RECORDER = 'sparx_agency/tasks/planning/objnav_benchmark_runtime/recording.py'
FIXED_BLOB = 'e650162eece8ee48c7af5e38fc9ecb3aa2c84b91'
BOUNDARY = 'recorder-transition.json'


def verify_patch(repo, previous, current):
    """Prove every other Python source, including all algorithms and evaluator, is identical."""
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=repo)
    require(previous['revision']==ORIGINAL and git('rev-parse','HEAD^').decode().strip()==ORIGINAL,
            'Unapproved recorder predecessor')
    require(git('diff','--name-only',ORIGINAL,'HEAD','--','sparx_agency').decode().splitlines()==[RECORDER]
            and git('hash-object',RECORDER).decode().strip()==FIXED_BLOB, 'Non-recorder package change')
    require(previous == dict(current, revision=previous['revision'],source=previous['source']), 'Scientific inputs changed')
    package = repo/'sparx_agency'
    sha = hashlib.sha256()
    for f in sorted(package.rglob('*.py')):
        sha.update(f.relative_to(package).as_posix().encode()+b'\0')
        sha.update(git('show',ORIGINAL+':'+RECORDER) if f==repo/RECORDER else f.read_bytes())
    require(sha.hexdigest()==previous['source'] and source_fingerprint(package)==current['source'], 'Source drift')


def certify(repo: Path, root: Path, previous: dict, current: dict):
    """Freeze exact pre-fix journal prefixes once, while all workers are stopped."""
    require(not (root/BOUNDARY).exists() and not (root/'on').exists(), 'Unexpected migration state')
    verify_patch(repo,previous,current)
    prefixes = {}
    retained = set()
    before = read(root/'control.json')
    require(before['source_sha256']==previous['source'], 'Original control mismatch')
    for path in sorted((root/'off').glob('*/shard_*/run.json')):
        meta = read(path)
        cfg = meta['config']
        require(meta['git']==ORIGINAL[:8] and not meta['resumes'] and cfg['source_sha256']==previous['source'], 'Unknown initial worker')
        original = (path.parent/'episodes.jsonl').read_bytes()
        ids = []
        for line in original.splitlines(keepends=True):
            row = json.loads(line)
            eid = row['episode_id']
            require(line.endswith(b'\n') and not row['agent_error'] and eid not in retained, 'Invalid original record')
            rec = recording(path.parent,eid)
            trace = read(rec/'trace_summary.json')
            with gzip.open(rec/'steps.jsonl.gz') as stream:
                raw = stream.read()
            require(hashlib.sha256(raw).hexdigest()==trace['steps_sha256'], 'Original trace drift')
            require(not any(json.loads(step)['method']['search']['spawn_paused'] for step in raw.splitlines()),
                    'Recorder change would affect a scored step')
            ids.append(eid)
            retained.add(eid)
        require(ids==cfg['selected_episode_ids'][:len(ids)], 'Invalid pre-fix episode order')
        prefixes[str(path.parent.relative_to(root))] = dict(ids=ids, config=digest(cfg), bytes=len(original),
            sha256=hashlib.sha256(original).hexdigest())
    require(len(retained)==44 and len(prefixes)==6, 'Unexpected incident boundary')
    save(root/BOUNDARY,dict(original_revision=ORIGINAL,original_source=previous['source'],
         revision=current['revision'],source=current['source'],original_control=digest(before),
         changed_package_file=RECORDER,recorder_blob=FIXED_BLOB,prefixes=prefixes,
         reason='Preserve held frontier geometry during spawn recovery; no paused step in original 44 episodes.'))


def attach_transition(repo, root, plan):
    previous = read(root/'experiment.json')
    verify_patch(repo,previous,plan)
    info = read(root/BOUNDARY)
    require(info['revision']==plan['revision'] and info['source']==plan['source'] and
            info['original_revision']==previous['revision'] and info['original_source']==previous['source'] and
            info['original_control']==digest(read(root/'control.json')) and info['recorder_blob']==FIXED_BLOB,
            'Unexpected recorder transition')
    return dict(plan,recorder_transition=info)


def shard_plan(root, folder, plan, meta, final=False):
    """Check both actual revisions and the evaluator's source-only resume entry on each affected shard."""
    info = plan.get('recorder_transition')
    key = str(folder.relative_to(root))
    prefix = info['prefixes'].get(key) if info else None
    if prefix is None:
        require(meta['config']['source_sha256']==plan['source'], 'Source drift')
        require(all(not a['config_changes'] for a in meta.get('resumes',[])), 'Unexpected resume changes')
        return plan
    require(meta['git']==ORIGINAL[:8] and digest(meta['config'])==prefix['config'], 'Original worker control mismatch')
    with (folder/'episodes.jsonl').open('rb') as stream:
        require(hashlib.sha256(stream.read(prefix['bytes'])).hexdigest()==prefix['sha256'], 'Original score prefix changed')
    if final:
        require(meta['resumes'] and meta['resumes'][0]['episodes_done']==len(prefix['ids']), 'Missing transition receipt')
    change = dict(source_sha256=dict(recorded=info['original_source'],resumed=info['source']))
    for resume in meta.get('resumes',[]):
        require(resume['config_changes']==change and resume['git']==info['revision'][:len(resume['git'])]
                and len(resume['git'])>=7, 'Unexpected resume changes')
    return dict(plan,source=info['original_source'])


def control_lock(root, plan, control, lock):
    """Compare every scientific field; include both proven recorder identities in the paired signature."""
    if 'recorder_transition' not in plan:
        lock(root/'control.json',control)
        return control
    recorded = read(root/'control.json')
    info = plan['recorder_transition']
    require(recorded==dict(control,source_sha256=info['original_source']) and
            control['source_sha256'] in (info['original_source'],info['source']), 'Non-recorder runtime drift')
    return dict(recorded,recorder_transition_sha256=digest(info))

