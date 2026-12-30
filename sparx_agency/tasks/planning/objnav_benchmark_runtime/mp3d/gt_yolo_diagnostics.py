"""Post-run metrics. The semantic replay has no agent, detector service or VLM client."""
import csv
import hashlib
import json
import math

import numpy as np

from sparx_agency.core.common.math.bbox import iou
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import mp3d_label_mapper
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.mp3d_categories import MP3D_TABLE
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.perception import GroundTruthDetector
from sparx_agency.tasks.planning.objnav_benchmark_runtime.ground_truth.source import GroundTruthSource
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.env import MP3DEnv
from sparx_agency.tasks.planning.objnav_benchmark_runtime.policy_factory import detector_vocabulary


MATCH_IOU = 0.5
POSE_FIELDS = ('x', 'y', 'z', 'yaw', 'camera_pitch')


def check_pose(actual, expected):
    if len(actual) != len(POSE_FIELDS) or len(expected) != len(POSE_FIELDS):
        raise ValueError('Expected xyz, yaw and camera pitch')
    delta = [float(a)-float(b) for a, b in zip(actual, expected)]
    delta[3] = math.atan2(math.sin(delta[3]), math.cos(delta[3]))
    if not all(math.isfinite(d) and abs(d) <= 1e-4 for d in delta):
        raise ValueError(f'Recorded/replayed pose mismatch: {actual} vs {expected}')


class ReferenceReplay:
    def __init__(self, dataset, seed, gpu):
        self.mapper = mp3d_label_mapper()
        self.source = GroundTruthSource(self.mapper, MP3D_TABLE, vocabulary=detector_vocabulary('rpt', self.mapper))
        self.detector = GroundTruthDetector(self.source)
        self.env = MP3DEnv(dataset, dataset.protocol, seed, gpu, ground_truth=self.source)
        self.goals = dataset.goal_instances(next(iter(dataset.scene_counts)))

    def begin(self, eid):
        episode, obs = self.env.reset(eid)
        self.target = self.mapper.target_labels(episode.target_category)
        self.detector.set_episode_prompts(self.target.accept_labels)
        self.goal_ids = self.goals[episode.target_category]
        return obs

    def boxes(self, obs):
        # Only published goal instances count, not chairs/cabinets merely sharing an alias.
        ids = self.source.lookup(obs.rgb)
        if not np.isin(ids, list(self.goal_ids)).any():
            return []
        result = []
        for d in self.detector.detect(obs.rgb):
            instance = self.detector.last_instances_by_box[d.xyxy]
            if instance in self.goal_ids:
                result.append((d.xyxy, instance))
        return result

    def range_m(self, obs, instance):
        mask = self.detector.last_consistent.get(instance)
        if mask is None:
            mask = self.source.lookup(obs.rgb) == instance
        y, x = np.nonzero(mask & np.isfinite(obs.depth_m) & (obs.depth_m > obs.camera.min_depth_m)
                          & (obs.depth_m < obs.camera.max_depth_m))
        if not len(x):
            return None
        k = obs.camera.intrinsics
        return float(np.median(obs.depth_m[y, x] * np.sqrt(1 + ((x-k.cx)/k.fx)**2 + ((y-k.cy)/k.fy)**2)))


def failure_mode(row, visible, detected):
    if row['success']:
        return 'success'
    if row['termination'] == 'stop':
        return 'false_stop'
    if row['termination'] == 'step_limit':
        return ('step_limit_after_detection' if detected else
                'step_limit_target_missed' if visible else 'step_limit_target_not_visible')
    raise ValueError('Unexpected termination: %r' % row['termination'])


def recording(root, eid):
    return root/'recordings'/hashlib.sha256(eid.encode()).hexdigest()[:12]


def episode(root, arm, row, config, grid, replay):
    eid = row['episode_id']; rec = recording(root, eid)
    meta = json.loads((rec/'episode.json').read_text())
    if (meta['episode_id'], meta['scene'], meta['target']) != (eid, row['scene_id'], row['target_category']):
        raise ValueError(f'Mislabeled recording: {rec}')
    with (rec/'trajectory.csv').open() as stream:
        traj = list(csv.DictReader(stream))
    n = row['steps']
    if [int(p['step']) for p in traj] != list(range(n+1)) or not n:
        raise ValueError(f'Incomplete trajectory: {rec}')
    poses = np.array([[float(p[k]) for k in POSE_FIELDS] for p in traj]); dtg = [float(p['distance_to_goal_m']) for p in traj]
    if not math.isclose(dtg[-1], row['distance_to_goal_m'], abs_tol=1e-4):
        raise ValueError(f'Trajectory and score have different terminal distances: {eid}')
    obs = replay.begin(eid)
    cutoff = first_claim = first_range = None
    evidence, atlas = [], []
    locks = false_locks = unknown_locks = visible_frames = matched_frames = calls = decisions = 0
    prior_lock = None
    with (rec/'steps.jsonl').open() as stream:
        for t, line in enumerate(stream):
            r = json.loads(line); m = r['method']; closing = m['target_closing']
            if t >= n or r['step'] != t or obs.step != t:
                raise ValueError(f'Missing, duplicate or extra decision: {eid} step {t}')
            check_pose([r['pose'][k] for k in POSE_FIELDS], poses[t])
            check_pose([getattr(obs.pose, k) for k in POSE_FIELDS], poses[t])
            levels = {f['id']: f['elevation_m'] for f in m['floor_atlas'].get('floors', [])}
            levels.setdefault(m['floor_id'], obs.pose.z)  # also covers a single-storey map without an atlas
            atlas.append(levels)
            refs = replay.boxes(obs); evidence.append([b for b, _ in refs]); visible_frames += bool(refs)
            dets = [d['xyxy'] for d in m['detections'] if replay.target.accepts(d['label']) and
                    d['confidence'] >= config['method']['adaptation']['detection_confidence']
                    and m['perception']['observation_step'] == t]
            if dets and first_claim is None:
                first_claim = t
            match, instance = max(((iou(d, b), i) for d in dets for b, i in refs), default=(0, None))
            if match >= MATCH_IOU:
                matched_frames += 1
                if cutoff is None:
                    cutoff, first_range = t, replay.range_m(obs, instance)
            lock = closing['started_step'] if closing['locked'] else None
            if lock is not None and lock != prior_lock:
                locks += 1
                seen = closing['last_seen_step']; box = closing['bbox']
                if not box or not 0 <= seen <= t:
                    unknown_locks += 1
                elif not any(iou(box, ref) >= MATCH_IOU for ref in evidence[seen]):
                    false_locks += 1
            prior_lock = lock
            count = m['control_counters']['frontier_vlm']
            if count < calls:
                raise ValueError(f'Nonmonotonic VLM counter: {eid}')
            calls = count
            action = DiscreteAction[r['decision']['action']]
            if (action == DiscreteAction.STOP) != (t == n-1 and row['termination'] == 'stop'):
                raise ValueError(f'STOP in trace disagrees with episode termination: {eid} step {t}')
            obs = replay.env.step(action); decisions += 1
    if decisions != n or not replay.env.episode_over:
        raise ValueError(f'Incomplete action replay: {eid}')
    check_pose([getattr(obs.pose, k) for k in POSE_FIELDS], poses[-1])
    entries, returns = grid.traffic(poses[:, :3])
    with np.load(rec/'map_journal.npz', allow_pickle=False) as journal:
        end_coverage = grid.coverage(journal, atlas, n)
        coverage = end_coverage if cutoff is None else grid.coverage(journal, atlas, cutoff)
    result = dict(arm=arm, episode_id=eid, target=row['target_category'], success=int(row['success']),
                  spl=row['spl'], dtg_m=dtg[-1], steps=n, coverage_pct=coverage, end_coverage_pct=end_coverage,
                  revisits=int(returns.sum()), locks=locks, false_locks=false_locks, unjudged_locks=unknown_locks,
                  vlm_calls=calls, first_report_step=first_claim, first_report_dtg_m=None if first_claim is None else dtg[first_claim],
                  first_detection_step=cutoff, first_detection_dtg_m=None if cutoff is None else dtg[cutoff],
                  first_detection_range_m=first_range, visible_frames=visible_frames, matched_frames=matched_frames,
                  failure_mode=failure_mode(row, visible_frames, matched_frames),
                  target_missed=int(not row['success'] and visible_frames > 0 and not matched_frames))
    return result, entries, returns, poses[0]
