"""Upstream's env factory, with the dataset cut to the episodes still to run.

A module of its own so that habitat's forkserver child, which shares nothing
with the parent, can import it. The selection travels in the environment.
"""
from __future__ import annotations

import os
from pathlib import Path

SCENE_VARIABLE, EPISODES_VARIABLE = "ASCENT_RUN_SCENE", "ASCENT_RUN_EPISODES"


def make_gym_from_config(config):
    from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
    from habitat.gym.gym_definitions import make_gym_from_config as upstream

    scene = os.environ[SCENE_VARIABLE]
    pending = set(os.environ[EPISODES_VARIABLE].split(","))
    original = ObjectNavDatasetV1.from_json

    def from_json(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.episodes = [e for e in self.episodes
                         if Path(e.scene_id).name.split(".")[0] == scene and e.episode_id in pending]

    ObjectNavDatasetV1.from_json = from_json
    return upstream(config)
