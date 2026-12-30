"""Execute ASCENT's target path on Lab sensors, leaving house exploration to RPT.

At 8f7bbf90 the post-action overrides inspect the *preceding* history, not
the proposed action. A pending _explore slot survives iff act did not
override it. Record the actual RPT action before the next observation,
including after rejection on the very same decision.
"""
from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
import random
from typing import Any

import numpy as np
import requests

from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.labels.datasets.mp3d import CATEGORIES
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.evidence import Evidence, array_id
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import (
    checkout, load_reference, source_context)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.llm import public_service_url


PENDING = -1  # Not a legal Habitat action; never sent to the simulator.
FRONTIER_MODEL = 'blip2_image_text_matching/pretrain'
FRONTIER_PROMPT = 'Seems like there is a {} ahead.'
ROUTES = {'_coco_object_detector': 'dfine', '_object_detector': 'gdino', '_mobile_sam': 'mobile_sam',
          '_itm': 'blip2itm', '_ram': 'ram'}


def _adapter(base):
    class WithRPT(base):
        def _explore(self, observations, env, masks):
            self.evidence.delegated = True
            if self.evidence.mode != 'navigate':
                self.evidence.mode = 'explore'
            return self._stop_action.new_full((1, 1), PENDING)

        def _initialize(self, env, masks):
            self.evidence.mode = 'initialize'
            return super()._initialize(env, masks)

        def _navigate(self, observations, goal, *args, **kwargs):
            self.evidence.navigating(self, goal)
            return super()._navigate(observations, goal, *args, **kwargs)

        def _cache_observations(self, observations, env):
            super()._cache_observations(observations, env)
            cache = self._observations_cache[env]
            self.evidence.filtered_depth = array_id(cache['depth'])
            self.evidence.transform = cache['tf_camera_to_episodic'].tolist()

    return WithRPT


def _owned_action(actor, index, input_pitch):
    """Return the native action, or reserve the history slot for a search action.

    act() can propose a stair traversal or undo a search LOOK without ever
    entering _explore. Neither is target closing. Keep floor-map updates,
    but do not let a discarded motion change the next camera transform.
    """
    if index == PENDING:
        if not actor.evidence.delegated:
            raise RuntimeError('Unexpected native exploration request')
        return None
    action = DiscreteAction(index)
    if action == DiscreteAction.STOP or actor.evidence.mode != 'stair_or_pitch':
        return action
    maps = actor._map_controller
    if maps._climb_stair_over[0] and (not maps._done_initializing[0] or
                                      maps._object_map[0].has_object(maps._target_object[0])):
        return action  # Leveling before initialization or aligning to a remembered target.
    actor.evidence.delegated = True
    actor._pitch_angle[0] = input_pitch
    actor.history_action[0][-1] = PENDING
    return None


class NativePipeline:
    """One single-environment ASCENT actor per benchmark worker, lazily allocated."""

    def __init__(self, args, *, legacy=False, ground_truth=None):
        self.ground_truth = ground_truth  # GroundTruthClients in place of D-FINE, GroundingDINO and MobileSAM.
        self.url = public_service_url(args.detector_url)
        if (getattr(args, 'segmenter_url', None) and public_service_url(args.segmenter_url) != self.url
                or getattr(args, 'segmenter_model', None) not in (None, 'mobile_sam.pt')):
            raise ValueError('ASCENT requires the native MobileSAM route on --detector-url, not a separate segmenter')
        self.root = checkout()
        self.base, self.config, self.receipt = load_reference(self.root)
        self.timeout_s = getattr(args, 'detector_timeout_s', 30.0)
        self.legacy = legacy
        self.actor: Any = None  # Dynamic subclass from the verified external checkout.
        self.identity = None
        self.pending = False
        seed = self.config.habitat.seed
        self._np_state = np.random.RandomState(seed).get_state()
        self._random_state = random.Random(seed).getstate()

    @property
    def ground_truth_semantics(self):
        return self.ground_truth is not None

    def health(self):
        response = requests.get(self.url + '/health', timeout=self.timeout_s)
        response.raise_for_status()
        data = response.json()
        ram_device = 'cpu' if self.receipt['packages']['profile'] == 'sm120' else 'cuda:0'
        if (data.get('frontier_route') != '/frontier_itc' or data.get('source') != self.receipt['source']
                or data.get('packages') != self.receipt['packages']
                or data.get('ram', {}).get('device') != ram_device
                or self.identity is not None and self.identity != data):
            raise RuntimeError('ASCENT source, packages or model host changed; use the pinned native service')
        self.identity = data
        return data

    def score_frontier(self, target, sheet):
        """Use the shared network, never the target controller's stored similarity."""
        wire = import_module('model_api.server_wrapper_out')
        payload = dict(image=wire.image_to_str(sheet, quality=90), method='cosine', txt=FRONTIER_PROMPT.format(target))
        response = requests.post(self.url + '/frontier_itc', json=payload, timeout=self.timeout_s)
        response.raise_for_status()
        score = response.json()['response']
        if type(score) not in (int, float) or not np.isfinite(score):
            raise ValueError('Invalid BLIP-2 frontier similarity')
        return float(np.clip(score, 0., 1.))

    @contextmanager
    def _random_stream(self):
        """Keep upstream's process-wide MT19937 sequence independent of RPT and Lab workers."""
        old_np, old_py = np.random.get_state(), random.getstate()
        np.random.set_state(self._np_state)
        random.setstate(self._random_state)
        try:
            yield
        finally:
            self._np_state, self._random_state = np.random.get_state(), random.getstate()
            np.random.set_state(old_np)
            random.setstate(old_py)

    def reset(self, episode):
        if episode.target_category not in CATEGORIES or episode.max_steps != self.config.habitat.environment.max_episode_steps:
            raise ValueError('ASCENT requires the MP3D task categories and original action budget')
        self.health()
        if self.actor is None:
            self.torch = import_module('torch')
            self.batch = import_module('habitat_baselines.utils.common').batch_obs
            with source_context(self.root), self._random_stream():
                self.torch.manual_seed(self.config.habitat.seed)
                if self.config.habitat_baselines.force_torch_single_threaded:
                    self.torch.set_num_threads(1)
                actor_type = _adapter(self.base)
                self.actor = actor_type.from_config(self.config, import_module('gym').spaces.Discrete(6))
                self.actor.eval()
                for attr, route in ROUTES.items():
                    getattr(self.actor._map_controller, attr).url = f'{self.url}/{route}'
                if self.ground_truth is not None:
                    self.ground_truth.install(self.actor._map_controller)
                self.actor.evidence = Evidence(self.actor)
        self.goal_id = CATEGORIES.index(episode.target_category)
        if self.ground_truth is not None:
            self.ground_truth.begin_episode(episode.target_category)
        self.next_step = 0
        self.pending = False

    def step(self, obs):
        if self.actor is None or self.pending or obs.step != self.next_step:
            raise RuntimeError('Expected exactly one emitted action per ASCENT observation')
        if not hasattr(obs, 'sensors') or obs.sensors['objectgoal'].item() != self.goal_id:
            raise ValueError('Missing Lab sensor observation or wrong MP3D task ID')
        actor, torch = self.actor, self.torch
        self.input_pitch = actor._pitch_angle[0] if obs.step else 0
        evidence = actor.evidence
        evidence.begin(actor, obs.step)
        # _get_policy_info draws contours on its cached RGB. It must never mark the search input.
        batch = self.batch([dict(obs.sensors, rgb=obs.rgb.copy())], device=actor.device)
        masks = torch.tensor([[obs.step != 0]], device=actor.device, dtype=torch.bool)
        # Upstream creates and removes relative lockfiles on every request.
        with source_context(self.root), self._random_stream(), torch.inference_mode():
            result = actor.act(batch, None, None, masks)
        index = result.actions.item()
        action = _owned_action(actor, index, self.input_pitch)
        update = evidence.finish(actor, obs, action)
        if action is None and index != PENDING:
            update.trace['exploration_proposal'] = DiscreteAction(index).name
        update.trace.update(filtered_depth=evidence.filtered_depth, camera_to_episode=evidence.transform)
        if self.ground_truth is not None:
            update.trace['ground_truth'] = dict(self.ground_truth.counts)
        self.pending = True
        self.next_step += 1
        return update

    def emitted(self, action):
        if not self.pending:
            raise RuntimeError('No pending native action')
        actor = self.actor
        history = actor.history_action[0]
        if self.legacy or history[-1] == PENDING:
            history[-1] = int(action)
            # The ablation consumes detections, never the actor's proposed camera move.
            if self.legacy:
                actor._pitch_angle[0] = self.input_pitch
            if action == DiscreteAction.LOOK_DOWN:
                actor._pitch_angle[0] -= actor._pitch_angle_offset
            elif action == DiscreteAction.LOOK_UP:
                actor._pitch_angle[0] += actor._pitch_angle_offset
        elif history[-1] != int(action):
            raise RuntimeError('A native action was overridden by ObjectNav')
        self.pending = False
