"""Independent ASCENT target invocation for replay only; no GroundTruthSource or RPT.

Return recorded search actions at _explore and for non-target stair/camera
movement. The original actor still computes and records its own proposals.
Never feed a recorded detection, score, pose or target decision to the actor.
"""
from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
import math
import random
from typing import Any

import numpy as np

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.tasks.planning.objnav_benchmark_runtime.inference_trace import trace_action
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.comparison import exchanges
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.environment import active_settings
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.evidence import (
    ObservedPointNav, ObservedScores, array_id, memory_state)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import source_context


@contextmanager
def _lab_random():
    # The release uses a vector env in a separate process. Lab.seed and its
    # measurements must not consume or rewind the actor's cloud-sampling RNG.
    py, np_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


class ReferenceActor:
    def __init__(self, root, url, scenes, episodes, scene):
        self.frame: dict[str, Any] = {}
        with source_context(root):
            gym, habitat = import_module('gym'), import_module('habitat')
            torch = self.torch = import_module('torch')
            run = import_module('ascent.run')
            self.batch = import_module('habitat_baselines.utils.common').batch_obs
            cfg = run.get_config('experiments/eval_ascent_mp3d.yaml')
            seed = cfg.habitat.seed
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if cfg.habitat_baselines.force_torch_single_threaded:
                torch.set_num_threads(1)
            with habitat.config.read_write(cfg):
                cfg.habitat.dataset.scenes_dir = str(scenes)
                cfg.habitat.dataset.data_path = str(episodes / '{split}.json.gz')
                cfg.habitat.dataset.content_scenes = [scene]
                cfg.habitat.dataset.split = cfg.habitat_baselines.eval.split
                if cfg.habitat_baselines.eval.video_option:
                    cfg.habitat.simulator.debug_render = True
            with _lab_random():
                self.lab = habitat.Env(config=cfg)
                self.lab.seed(seed)
                self.active = active_settings(self.lab.sim)
            self.actor = run.ascent_policy.Ascent_Policy.from_config(cfg, gym.spaces.Discrete(6))
            self.actor.eval()
        self.root = root
        self.maps = self.actor._map_controller
        if url:
            self.maps._coco_object_detector.url = url + '/dfine'
            self.maps._object_detector.url = url + '/gdino'
            self.maps._mobile_sam.url = url + '/mobile_sam'
            self.maps._ram.url = url + '/ram'
            self.maps._itm.url = url + '/blip2itm'
        self._observe_methods()

    def _observe_methods(self):
        actor, maps = self.actor, self.maps
        self.scores = maps._blip_cosine = ObservedScores(maps._blip_cosine)
        self.nav = actor._pointnav_policy[0] = ObservedPointNav(actor._pointnav_policy[0])
        segment = maps._mobile_sam.segment_bbox
        initialize, navigate, cache = actor._initialize, actor._navigate, actor._cache_observations

        def mask(image, bbox):
            result = segment(image, bbox)
            self.frame['masks'].append(dict(xyxy=bbox, pixels=int(np.count_nonzero(result)), mask=array_id(result)))
            return result

        def initializing(*args, **kwargs):
            self.frame['mode'] = 'initialize'
            return initialize(*args, **kwargs)

        def approaching(observations, goal, *args, **kwargs):
            self.frame.update(mode='navigate', goal=goal.tolist(), approach_steps=actor._try_to_navigate_step[0] + 1,
                              before_navigation=memory_state(maps._object_map[0]))
            return navigate(observations, goal, *args, **kwargs)

        def cached(*args, **kwargs):
            cache(*args, **kwargs)
            data = actor._observations_cache[0]
            self.frame.update(filtered_depth=array_id(data['depth']), transform=data['tf_camera_to_episodic'].tolist())

        maps._mobile_sam.segment_bbox = mask
        actor._initialize, actor._navigate, actor._cache_observations = initializing, approaching, cached
        actor._explore = self._external_action

    def _external_action(self, observations, env, masks):
        self.frame['delegated'] = True
        if self.frame['mode'] == 'navigate':
            # Far timeout follows a real controller call. Near rejection returns before it.
            self.frame['rejection'] = 'timeout' if any('action' in c for c in self.nav.calls) else 'unverified'
        else:
            self.frame['mode'] = 'explore'
        if self.external == DiscreteAction.LOOK_DOWN:
            self.actor._pitch_angle[env] -= self.actor._pitch_angle_offset
        elif self.external == DiscreteAction.LOOK_UP:
            self.actor._pitch_angle[env] += self.actor._pitch_angle_offset
        return self.torch.tensor([[int(self.external)]], device=masks.device)

    def _read_state(self, http, result, input_pitch):
        maps = self.maps
        events = exchanges(http)
        targets = []
        if events['proposals']:
            detections = maps.target_detection_list[0]
            for i, phrase in enumerate(detections.phrases):
                targets.append(dict(phrase=phrase, score=float(detections.logits[i]), xyxy=self.frame['masks'][i]['xyxy']))
        distance = maps.cur_dis_to_goal[0]
        action = DiscreteAction(result.env_actions.item())
        # Use the reference's target flag, not the adapter or a logged ownership flag.
        # A native STOP, target alignment or initialization must never be injected.
        if (self.frame['mode'] == 'stair_or_pitch' and action != DiscreteAction.STOP and
                (not maps._climb_stair_over[0] or
                 (maps._done_initializing[0] and not result.policy_info[0]['target_detected']))):
            self.frame['exploration_proposal'] = action.name
            self.frame['delegated'] = True
            action = self.external
            self.actor.history_action[0][-1] = int(action)
            tilt = (action == DiscreteAction.LOOK_UP) - (action == DiscreteAction.LOOK_DOWN)
            self.actor._pitch_angle[0] = input_pitch + tilt * self.actor._pitch_angle_offset
        return dict(self.frame, **events, targets=targets, memory=[memory_state(m) for m in maps._object_map_list[0]],
                    floor=[maps._cur_floor_index[0], maps._obstacle_map[0]._floor_num_steps - 1],
                    distance=float(distance) if math.isfinite(distance) else None, pointnav=self.nav.calls,
                    blip=self.scores.current, reads=self.scores.reads,
                    confirmed=bool(maps._double_check_goal[0]), approaching=bool(self.actor._try_to_navigate[0]),
                    action=action.name, stop=action == DiscreteAction.STOP)

    def replay(self, episode_id, actions):
        """Drive a fresh Lab reset with the recorded actions, even when a proposal differs."""
        scene, index = episode_id.split('/')
        with _lab_random():
            self.lab.current_episode = self.lab.episodes[int(index)]
            if not self.lab.current_episode.scene_id.endswith('/' + scene + '.glb'):
                raise ValueError('Wrong scene selected for direct ASCENT replay')
            obs = self.lab.reset()
        frames = []
        torch, device = self.torch, self.actor.device
        hidden = torch.zeros((1, 0, 512), device=device)
        previous = torch.zeros((1, 1), device=device, dtype=torch.long)
        for t, action in enumerate(actions):
            self.external = DiscreteAction[action]
            self.scores.reads, self.nav.calls = [], []
            sensors = {k: array_id(obs[k]) for k in ('objectgoal', 'gps', 'compass', 'heading', 'depth')}
            self.frame = dict(step=t, rgb=array_id(obs['rgb']), sensors=sensors, mode='stair_or_pitch', masks=[],
                              delegated=False, before_navigation=None, goal=None, approach_steps=None, rejection=None)
            batch = self.batch([obs], device=device)
            masks = torch.tensor([[t != 0]], device=device, dtype=torch.bool)
            input_pitch = self.actor._pitch_angle[0] if t else 0
            with source_context(self.root), torch.inference_mode(), trace_action(None) as audit:
                result = self.actor.act(batch, hidden, previous, masks, deterministic=False)
            frame = self._read_state(audit['http'], result, input_pitch)
            previous.fill_(int(DiscreteAction[frame['action']]))
            frames.append(frame)
            with _lab_random():
                obs = self.lab.step(int(self.external))
        return frames
