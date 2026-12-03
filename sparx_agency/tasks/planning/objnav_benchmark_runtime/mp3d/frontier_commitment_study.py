"""Paired score-once hard-64 study. Fresh runs with either a service detector or reference Ideal (GT) masks."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from sparx_agency.tasks.planning.objnav_benchmark.results_io import write_atomically
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.standard_inputs import STANDARD_INPUTS
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import run, vlm_sequence_runtime as rt
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.frontier_paired import THREE_VIEW_TAG, hard_selection
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import checkout
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.vlm_sequence_records import read, save
from sparx_agency.tasks.planning.objnav_benchmark_runtime.provenance import source_fingerprint
from sparx_agency.tasks.planning.objnav_benchmark_runtime.recording import PolicyProbe


BEFORE = '5f4ffa3d032d3c4638c9d380f64097ec84f9c011'
ARMS = ('before', 'candidate')


class MotionAudit(PolicyProbe):
    """Passive counters on the issued policy commands, with the same sensor contract in both arms."""

    @property
    def converter_params(self):
        return self.policy.converter_params

    def configuration(self):
        return self.policy.configuration()

    def reset(self, episode, target):
        super().reset(episode, target)
        self.mid_route = self.no_target = 0
        self.bump = False

    def notify_blocked(self, observation):
        self.bump = True
        super().notify_blocked(observation)

    def plan(self, observation):
        p, old = self.policy, self.command
        old_id = old.info.get('frontier_id') if old is not None else None
        calls, floor = p.solver.calls, p.mapping.floor_id
        obstructed = p.route_memory.stats.get('cleared:route_obstructed', 0)
        cmd = super().plan(observation)
        owner = cmd.info.get('kind')
        searching = owner not in ('warmup', 'target_closing') and p._action_owner != 'target_closing' and not cmd.stop
        if searching and not cmd.waypoints and cmd.info.get('frontier_id') is None:
            self.no_target += 1
        if (searching and old_id is not None and old.waypoints and floor == p.mapping.floor_id and not self.bump
                and calls < p.solver.calls and obstructed == p.route_memory.stats.get('cleared:route_obstructed', 0)):
            node = p.frontiers.ledger.nodes.get(old_id)
            xy = observation.pose.x, observation.pose.y
            arrival = p.converter_params.goal_tolerance_m + p.last_world.resolution
            if (node is not None and node.visited_step is None and node.retired_step is None
                    and math.dist(xy, old.waypoints[-1]) > arrival):
                self.mid_route += p.solver.calls - calls
        self.bump = False
        return cmd

    def episode_info(self):
        return dict(super().episode_info(), route_audit=dict(mid_route=self.mid_route, no_target=self.no_target))


def freeze_working_python(repo, after, head):
    checkout(repo, after, head)
    changed = subprocess.check_output(['git', 'ls-files', '-mo', '-z', '--exclude-standard', '--', 'sparx_agency'],
                                      cwd=repo).split(b'\0')
    for path in {Path(os.fsdecode(f)) for f in changed if f.endswith(b'.py')}:
        if (repo/path).is_file():
            (after/path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo/path, after/path)
        else:
            (after/path).unlink()
    # Match the same input set the overlay uses. This workstation has an ignored, unrelated
    # 4,000+ file venv nested under localization; it is not part of any policy checkout.
    listed = subprocess.check_output(['git', 'ls-files', '-co', '-z', '--exclude-standard', '--', 'sparx_agency'],
                                     cwd=repo).split(b'\0')
    expected = {Path(os.fsdecode(f)) for f in listed if f.endswith(b'.py') and (repo/os.fsdecode(f)).is_file()}
    actual = {p.relative_to(after) for p in (after/'sparx_agency').rglob('*.py')}
    if expected != actual or any((repo/p).read_bytes() != (after/p).read_bytes() for p in expected):
        raise ValueError('candidate snapshot differs from the working policy')


def prepare(root, reference, *, ideal_gt=False):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.hard400_plan import REPO
    reference = reference.resolve()
    if root == reference or root in reference.parents or reference in root.parents:
        raise ValueError('output and reference must be separate, non-nested directories')
    root.mkdir(exist_ok=True, parents=True)
    ids = read(reference/'ids.json')
    adm, canary = read(reference/'admission.json'), read(reference/'gpu_canary.json')
    if (ids != hard_selection() or len(set(ids)) != 64 or read(reference/'experiment.json')['seed'] != 17
            or adm['model']['name'] != THREE_VIEW_TAG or adm['placement']['backend'] != 'gpu'
            or canary['gpu']['digest'] != adm['model']['digest'] or canary['prompt_cache'] is not False
            or canary['request_slots'] != 1):
        raise ValueError('not the matched hard-64, single-slot, cache-disabled 3B GPU reference')
    reference_cfg = read(reference/'three_view'/ids[0].split('/')[0]/'run.json')['config']
    llm = reference_cfg['method']['llm']
    gt = None
    if ideal_gt:
        method = reference_cfg['method']
        if (reference_cfg.get('perception') != run.PERCEPTION_GROUND_TRUTH
                or not method['segmentation']['enabled'] or method['ground_truth_stairs'] is not False):
            raise ValueError('reference is not the Ideal (GT) detector + mask setting')
        gt = {k: method[k] for k in ('ground_truth', 'detector', 'segmenter', 'segmentation')}
    manifest = root/'commitment_study.json'
    if not manifest.exists():
        if any((root/name).exists() for name in (*ARMS, 'src-before', 'src-candidate', 'experiment.json')):
            raise ValueError('refusing to adopt an existing output or source snapshot')
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        checkout(REPO, root/'src-before', BEFORE)
        after = root/'src-candidate'
        freeze_working_python(REPO, after, head)
        save(root/'anchor.json', {'frontier_lifecycle': {'mode': 'anchor'}})
        save(manifest, dict(ids=ids, admission=adm, llm=llm, ideal_gt=gt, before=BEFORE, after_head=head,
                            sources={a: source_fingerprint(root/('src-'+a)/'sparx_agency') for a in ARMS}))
    spec = read(manifest)
    if (spec['ids'] != ids or spec['before'] != BEFORE or spec['admission'] != adm
            or spec['llm'] != llm or spec.get('ideal_gt') != gt):
        raise ValueError('changed study inputs')
    return spec


def detector_check():
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_detector import HttpDetector
    detector = HttpDetector(run.DEFAULT_DETECTOR_URL, run.detector_vocabulary('rpt', run.mp3d_label_mapper()),
                            timeout_s=5, expected_backend=run.STANDARD_DETECTOR, episode_scoped=True)
    identity = detector.health()
    if identity['device'] != 'cpu':
        raise ValueError('the GPU is reserved for the VLM; the matched detector must run on CPU')
    return identity


def check_arm(cfg, spec, *, llm_fields=None):
    method = cfg['method']
    llm = method['llm'] if llm_fields is None else {k: method['llm'].get(k) for k in llm_fields}
    if (cfg['selected_episode_ids'] != spec['ids'] or cfg['seed'] != 17 or not cfg['starts_validated']
            or cfg['excluded_unreachable_episode_ids']
            or method['pipeline_variant'] != 'rpt' or method['frontier_search']['lifecycle']['mode'] != 'anchor'
            or method['llm_identity']['digest'] != spec['admission']['model']['digest'] or llm != spec['llm']
            or method.get('llm_answers') or cfg['recording']['enabled']):
        raise ValueError('not a matched live, score-once VLM run')
    gt = spec.get('ideal_gt')
    if gt is not None:
        if (cfg.get('perception') != run.PERCEPTION_GROUND_TRUTH or cfg.get('policy_inputs') is not None
                or method.get('perception') != run.PERCEPTION_GROUND_TRUTH or method.get('ground_truth_semantics') is not True
                or method.get('ground_truth_stairs') is not False or method['segmentation']['enabled'] is not True
                or any(method[k]['metadata']['backend'] != 'ground_truth' for k in ('detector', 'segmenter'))
                or any(method.get(k) != v for k, v in gt.items())):
            raise ValueError('Ideal (GT) requires the reference visible-instance detector and exact masks')
    elif (cfg.get('policy_inputs') != STANDARD_INPUTS or method['detector']['metadata']['backend'] != run.STANDARD_DETECTOR
            or method['detector']['device'] != 'cpu' or cfg.get('perception') == run.PERCEPTION_GROUND_TRUTH
            or method.get('ground_truth') or method.get('ground_truth_semantics')):
        raise ValueError('not a matched standard-input service detector run')


def measured_worker(root, arm):
    spec = read(root/'commitment_study.json')
    sensors = (['--perception', run.PERCEPTION_GROUND_TRUTH, '--segmentation'] if spec.get('ideal_gt') is not None else
               ['--standard-inputs', '--perception', 'service', '--detector-backend', run.STANDARD_DETECTOR])
    return audited_run(root/arm, spec['ids'], spec['sources'][arm], root/'anchor.json', sensors + ['--software-render'],
                       lambda cfg: check_arm(cfg, spec))


def audited_run(dest, ids, fingerprint, profile, options, validate):
    """One measured worker. Import the policy from its own frozen tree, not the observer's tree."""
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.report import write_report
    if source_fingerprint() != fingerprint:
        raise ValueError('worker did not import the frozen arm')

    def observed(args):
        env, policy, mapper, cfg, issues = run.prepare(args)
        if not issues:
            try:
                validate(cfg)
            except ValueError as exc:
                issues.append(str(exc))
        return env, MotionAudit(policy) if not issues else policy, mapper, cfg, issues

    data = Path.home()/'datasets'
    args = [*options, '--agent', 'rpt', '--seed', '17', '--validate-starts',
            '--episodes-dir', str(data/'objectnav/mp3d/v1/val'), '--scenes-dir', str(data/'scene_datasets'),
            '--policy-config', str(profile), '--output', str(dest),
            '--scenes', *sorted({i.split('/')[0] for i in ids}), '--episode-ids', *ids]
    if (dest/'run.json').is_file():
        args.append('--resume')
    return run.run_main(args, benchmark='mp3d', parser=run.parser, label_mapper=run.mp3d_label_mapper,
                        protocol_for=run.protocol_for, prepare=observed, write_report=write_report,
                        expected_episode_ids=ids)


def gpu_shard(root, arm, index):
    spec = read(root/'experiment.json')
    ids = spec['shards'][int(index)]
    controls = dict(spec, ids=ids, admission=read(root/'admission.json'), ideal_gt={})
    dest = root/arm/ids[0].split('/')[0]/f'shard_{int(index):02d}'
    return audited_run(dest, ids, spec['sources'][arm], root/'anchor.json',
                       ['--allow-shared-gpu', '--perception', run.PERCEPTION_GROUND_TRUTH, '--segmentation'],
                       lambda cfg: check_arm(cfg, controls, llm_fields=spec['llm']))


def summarize(rows, ids):
    if len(ids) != 64 or len(set(ids)) != 64 or [r['episode_id'] for r in rows] != ids:
        raise ValueError('need all 64 distinct starts in the frozen order')
    steps = calls = mid = missing = 0
    for r in rows:
        p = r['agent_info']['policy']
        used = p['frontier_search']['calls']
        if (r['agent_error'] or r['termination'] == 'agent_error'
                or (used and used == p['exploration_fallback']['stats'].get('frontier_vlm_failures', 0))):
            raise ValueError('invalid or fallback-only episode: ' + r['episode_id'])
        steps += r['steps']
        calls += used
        mid += p['route_audit']['mid_route']
        missing += p['route_audit']['no_target']
    if not calls:
        raise ValueError('no measured VLM requests in the entire arm')
    return (sum(r['success'] for r in rows)/64, sum(r['spl'] for r in rows)/64, steps/64, calls, mid, missing)


def run_pair(root):
    spec = read(root/'commitment_study.json')
    digest = spec['admission']['model']['digest']
    if rt.tag_digest(THREE_VIEW_TAG) != digest or rt.api('/api/version') != spec['admission']['server']:
        raise ValueError('wrong GPU endpoint for the reference')
    if read(root/'anchor.json') != {'frontier_lifecycle': {'mode': 'anchor'}}:
        raise ValueError('both arms require anchored score-once mode')
    controls = None
    perception = 'Ideal (GT) detector + GT segmentation' if spec.get('ideal_gt') is not None else 'Grounding DINO, standard inputs'
    lines = [f'# Hard-64 route commitment: {perception}', '', f'64 matched starts, `{THREE_VIEW_TAG}` on GPU, `anchor` scoring.', '',
             '| Arm | SR | Mean SPL | Mean steps | VLM calls | Mid-route solves | No-target steps |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        src, dest = root/('src-'+arm), root/arm
        if source_fingerprint(src/'sparx_agency') != spec['sources'][arm]:
            raise ValueError('changed frozen policy: ' + arm)
        gpu = rt.resident_gpu_model(THREE_VIEW_TAG, digest)
        if gpu['size_vram'] != spec['admission']['placement']['vram_bytes']:
            raise ValueError('GPU residency differs from the reference')
        if not (dest/'summary.json').is_file():
            subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root), '--worker', arm],
                           cwd=src, env=dict(os.environ, PYTHONPATH=str(src), OBJNAV_REPO=str(src)), check=True)
        rt.resident_gpu_model(THREE_VIEW_TAG, digest)
        cfg = read(dest/'run.json')['config']
        check_arm(cfg, spec)
        if cfg.pop('source_sha256') != spec['sources'][arm]:
            raise ValueError('foreign or mixed run: ' + arm)
        if controls is not None and controls != cfg:
            raise ValueError('non-source configuration differs between arms')
        controls = cfg
        with (dest/'episodes.jsonl').open() as stream:
            sr, spl, steps, calls, mid, missing = summarize([json.loads(s) for s in stream], spec['ids'])
        lines.append(f'| {arm} | {sr:.4f} | {spl:.4f} | {steps:.2f} | {calls} | {mid} | {missing} |')
    write_atomically(root/'comparison.md', '\n'.join(lines))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ideal-gt', action='store_true', help='Freeze the reference GT detector and GT segmentation for both arms')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare-from', type=Path)
    group.add_argument('--check-detector', action='store_true')
    group.add_argument('--worker', choices=ARMS)
    group.add_argument('--gpu-shard', nargs=2, metavar=('ARM', 'INDEX'))
    opts = parser.parse_args()
    if opts.prepare_from:
        prepare(opts.output.resolve(), opts.prepare_from, ideal_gt=opts.ideal_gt)
    elif opts.ideal_gt:
        parser.error('--ideal-gt is selected when preparing a separate run directory')
    elif opts.check_detector:
        detector_check()
    elif opts.worker:
        raise SystemExit(measured_worker(opts.output.resolve(), opts.worker))
    elif opts.gpu_shard:
        raise SystemExit(gpu_shard(opts.output.resolve(), *opts.gpu_shard))
    else:
        run_pair(opts.output.resolve())
