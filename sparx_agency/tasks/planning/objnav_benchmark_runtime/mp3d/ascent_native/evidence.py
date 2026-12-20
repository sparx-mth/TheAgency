"""Read-only evidence from the release's own clients, maps and recurrent controller."""
from __future__ import annotations

import hashlib
import math

import numpy as np

from sparx_agency.core.planning.object_search.closing.ascent_handoff import AscentStep
from sparx_agency.core.planning.object_search.interfaces import Detection
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction


def array_id(array):
    data = np.ascontiguousarray(array)
    return dict(dtype=str(data.dtype), shape=list(data.shape), sha256=hashlib.sha256(data.tobytes()).hexdigest())


def memory_state(memory):
    """Include the fourth column and the actual dense grids, not a downsampled footprint."""
    coord = memory.last_target_coord
    return dict(clouds={name: array_id(cloud) for name, cloud in memory.clouds.items()},
                trusted={name: int(np.count_nonzero(cloud[:, 3] == 1)) for name, cloud in memory.clouds.items()},
                marked=array_id(memory._map), disabled=array_id(memory._disabled_object_map),
                marked_cells=int(memory._map.sum()), disabled_cells=int(memory._disabled_object_map.sum()),
                last_target_coord=None if coord is None else coord.tolist())


class ObservedScores(list):
    """Observe the original list reads at map_controller.py:772, not value-map writes."""

    def __init__(self, scores):
        super().__init__(scores)
        self.reads = []

    def __getitem__(self, index):
        score = super().__getitem__(index)
        self.reads.append(float(score))
        return score

    @property
    def current(self):
        """Inspect the value without counting the recorder as a verification check."""
        return float(super().__getitem__(0))


class ObservedPointNav:
    """Observe the wrapper itself: a learned STOP is not the near-range gate."""

    def __init__(self, controller):
        self.controller = controller
        self.calls = []

    def reset(self):
        self.calls.append({'reset': True})
        return self.controller.reset()

    def act(self, observations, masks, deterministic=False):
        policy = self.controller
        record = dict(depth=array_id(observations['depth'].detach().cpu().numpy()),
                      goal=observations['pointgoal_with_gps_compass'].tolist(), mask=masks.tolist(),
                      previous=policy.pointnav_prev_actions.tolist(), deterministic=deterministic)
        action = policy.act(observations, masks, deterministic=deterministic)
        record.update(action=int(action.item()),
                      hidden=array_id(policy.pointnav_test_recurrent_hidden_states.detach().cpu().numpy()))
        self.calls.append(record)
        return action


class ObservedClient:
    """Observe before map_controller filters GroundingDINO's main reply down to stairs."""

    def __init__(self, client, evidence, name):
        self.client, self.evidence, self.name = client, evidence, name

    def predict(self, image, **kwargs):
        result = self.client.predict(image, **kwargs)
        self.evidence.proposals.append(dict(branch=self.name, **kwargs, **result.to_json()))
        return result

    def segment_bbox(self, image, bbox):
        mask = self.client.segment_bbox(image, bbox)
        self.evidence.prompts.append((bbox, mask))
        return mask

    def cosine(self, image, txt):
        score = self.client.cosine(image, txt)
        self.evidence.similarities.append(dict(prompt=txt, score=score))
        return score


class Evidence:
    """One environment, one action at a time. Do not infer visibility from a stored cloud."""

    def __init__(self, actor):
        controller = actor._map_controller
        self.scores = controller._blip_cosine = ObservedScores(controller._blip_cosine)
        self.pointnav = ObservedPointNav(actor._pointnav_policy[0])
        actor._pointnav_policy[0] = self.pointnav
        for attr, name in (('_coco_object_detector', 'dfine'), ('_object_detector', 'gdino'),
                           ('_mobile_sam', 'mobile_sam'), ('_itm', 'blip2itm')):
            client = getattr(controller, attr)
            setattr(controller, attr, ObservedClient(client, self, name))

    def begin(self, actor, step):
        self.step = step
        self.mode = 'stair_or_pitch'
        self.delegated = False
        self.pointnav.calls = []
        self.scores.reads = []
        self.proposals, self.prompts, self.similarities = [], [], []
        self.navigation = {}

    def navigating(self, actor, goal):
        self.mode = 'navigate'
        previous = actor.min_distance_xy[0]
        self.navigation = dict(goal_xy=goal.tolist(), approach_steps=actor._try_to_navigate_step[0] + 1,
                               previous_near_m=float(previous) if math.isfinite(previous) else None,
                               before_navigation=memory_state(actor._map_controller._object_map[0]))

    def finish(self, actor, obs, action):
        controller = actor._map_controller
        targets, stairs = (), ()
        if self.proposals:  # target_detection_list can be stale on a new floor's skipped frame
            targets = self._boxes(controller.target_detection_list[0], 0)
            stairs = self._boxes(controller.non_coco_detection_list[0], len(targets), 'stairs')
        if len(self.prompts) != len(targets) + len(stairs):
            raise RuntimeError('Native MobileSAM box/mask alignment changed')
        segmentation = [dict(xyxy=box, pixels=int(np.count_nonzero(mask)), mask=array_id(mask))
                        for box, mask in self.prompts]
        detector = dict(rgb=array_id(obs.rgb), branches=self.proposals,
                        targets=[dict(phrase=d.cls, score=d.conf, xyxy=list(d.xyxy)) for d in targets],
                        skipped=not self.proposals)
        confirmed = bool(controller._double_check_goal[0])
        reads = self.scores.reads
        distance = controller.cur_dis_to_goal[0]
        trace = dict(step=self.step, mode=self.mode, floor=controller._cur_floor_index[0],
                     floor_step=controller._obstacle_map[0]._floor_num_steps - 1,
                     sensors={key: array_id(value) for key, value in obs.sensors.items()},
                     pointnav=self.pointnav.calls, pitch_degrees=actor._pitch_angle[0],
                     detector=detector, segmentation=segmentation, similarities=self.similarities,
                     blip_itc=self.scores.current, confirmed=confirmed,
                     verification=(dict(score=reads[0], capture_step=self.step - 1, checks=len(reads), reads=reads,
                                        result='confirmed' if confirmed else 'below_threshold') if reads else None),
                     approaching=bool(actor._try_to_navigate[0]), delegated=self.delegated,
                     range_m=float(distance) if math.isfinite(distance) else None,
                     memory=[memory_state(m) for m in controller._object_map_list[0]], **self.navigation)
        # Diagnostics only. The decision, including any override, has already been made by act().
        if self.mode == 'navigate' and self.delegated:
            trace['rejection'] = 'unverified' if distance < 1.0 else 'timeout'
        if self.step == actor.max_episode_steps - 1:
            trace.update(kind='last_step_stop', stop='budget')
        elif action == DiscreteAction.STOP and self.mode == 'navigate' and not self.delegated:
            gate = 'pointnav' if distance >= 1.0 else 'close_range' if distance <= 0.6 else 'near_delta'
            trace.update(target_stop=True, stop=gate, kind='target_stop')
        elif self.delegated and action is not None:
            trace['kind'] = 'ascent_history_override'
        else:
            trace['kind'] = {'initialize': 'warmup', 'navigate': 'target_closing'}.get(self.mode, self.mode)
        trace['native_action'] = action.name if action is not None else None
        masks = tuple(mask.astype(bool) for _, mask in self.prompts[:len(targets)])
        return AscentStep(action, trace, targets, stairs, masks)

    def _boxes(self, detections, start, label=None):
        # Use the exact pixel arguments ASCENT handed to SAM, even outside the image.
        return tuple(Detection(label or phrase, float(detections.logits[i]), tuple(self.prompts[start + i][0]))
                     for i, phrase in enumerate(detections.phrases))
