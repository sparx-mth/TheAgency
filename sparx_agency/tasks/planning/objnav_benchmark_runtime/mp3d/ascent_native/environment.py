"""ASCENT's actual MP3D Lab task, with separate inputs for search and target control."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np

from sparx_agency.core.mapping.detection.ascent_vocabulary import GOALS
from sparx_agency.core.planning.objnav.types.actions import DiscreteAction
from sparx_agency.core.planning.objnav.types.observation import ObjNavObservation
from sparx_agency.tasks.planning.objnav_benchmark_runtime.habitat.simulator import HabitatRGBDSimulator
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.env import MP3DEnv
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.evidence import array_id
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import checkout, load_reference


@dataclass(frozen=True, eq=False)
class AscentObservation(ObjNavObservation):
    """Only the non-privileged Lab sensors used in Ascent_Policy._cache_observations."""

    sensors: dict


def sensor_contract(config, protocol):
    """Check this run's composed sensor and motion configuration, not the CLI's claims."""
    sim = config.habitat.simulator
    body = sim.agents.main_agent
    rgb, depth = body.sim_sensors.rgb_sensor, body.sim_sensors.depth_sensor
    actions = config.habitat.task.actions
    if list(actions) != [action.name.lower() for action in DiscreteAction]:
        raise ValueError('Lab action order differs from ASCENT')
    for sensor in (rgb, depth):
        if (sensor.width, sensor.height, sensor.hfov, list(sensor.position), list(sensor.orientation),
                sensor.sensor_subtype, sensor.noise_model) != (
                protocol.width, protocol.height, protocol.hfov_deg, [0, protocol.camera_height_m, 0], [0, 0, 0],
                'PINHOLE', 'None'):
            raise ValueError('MP3D sensor intrinsics/extrinsics differ from ASCENT')
    if (not depth.normalize_depth or not sim.default_agent_navmesh or protocol.navmesh != 'agent' or
            (depth.min_depth, depth.max_depth, body.radius, body.height, sim.turn_angle, sim.forward_step_size,
             actions.look_up.tilt_angle, actions.look_down.tilt_angle, sim.habitat_sim_v0.allow_sliding,
             config.habitat.environment.max_episode_steps) !=
            (protocol.min_depth_m, protocol.max_depth_m, protocol.agent_radius_m, protocol.agent_height_m,
             protocol.turn_angle_deg, protocol.forward_step_m, protocol.tilt_angle_deg, protocol.tilt_angle_deg,
             protocol.allow_sliding, protocol.max_steps)):
        raise ValueError('MP3D action/depth/navmesh settings differ from ASCENT')
    convert = import_module('omegaconf').OmegaConf.to_container
    return dict(renderer=convert(sim.habitat_sim_v0, resolve=True), debug_render=sim.debug_render,
                sensors=convert(body.sim_sensors, resolve=True),
                navmesh=dict(radius=body.radius, height=body.height, max_climb=body.max_climb,
                             max_slope=body.max_slope, include_static_objects=sim.navmesh_include_static_objects),
                reset='Habitat-Lab published pose', depth='normalized Lab sensor before ObjectNav metric processing')


def active_settings(sim):
    """Read the binding's effective configuration and selected walkable mesh, not a CLI label."""
    cfg = sim.sim_config
    renderer = {key: getattr(cfg.sim_cfg, key) for key in (
        'gpu_device_id', 'enable_physics', 'frustum_culling', 'allow_sliding', 'enable_hbao')}
    sensors = {spec.uuid: dict(resolution=list(map(int, spec.resolution)), hfov=float(spec.hfov),
                               position=list(map(float, spec.position)), orientation=list(map(float, spec.orientation)),
                               gpu_transfer=spec.gpu2gpu_transfer, subtype=spec.sensor_subtype.name)
               for spec in cfg.agents[0].sensor_specifications}
    vertices = np.asarray(sim.pathfinder.build_navmesh_vertices(), dtype=np.float32)
    return dict(renderer=renderer, sensors=sensors, vertices=array_id(vertices))


class LabSimulator(HabitatRGBDSimulator):
    """Keep Lab in charge of reset, rendering, navmesh and all six actions.

    Reuse the common bridge for the *search* observations and evaluator-only
    measurements. Do not convert that lossy metric view back to a Lab depth.
    """

    def __init__(self, dataset, protocol, *, semantic=False):
        super().__init__(protocol.camera(), protocol.actions(), protocol.agent_radius_m, protocol.allow_sliding,
                         height_m=protocol.agent_height_m, navmesh=protocol.navmesh, depth_holes=protocol.depth_holes(),
                         semantic=semantic,
                         scene_dataset_config=dataset.semantic_scene_dataset_config() if semantic else None)
        if dataset.category_to_task_category_id != {c: i for i, c in enumerate(GOALS)}:
            raise ValueError('ASCENT needs the published 21 MP3D task IDs in VLFM order')
        _, self.config, _ = load_reference(checkout())
        self.contract = sensor_contract(self.config, protocol)
        self.dataset = dataset
        self.lab = None

    def _open(self, scene):
        habitat = import_module('habitat')
        cfg = deepcopy(self.config)
        with habitat.config.read_write(cfg):
            ds = cfg.habitat.dataset
            ds.split = self.dataset.protocol.split
            ds.data_path = str(self.dataset.episodes_dir / '{split}.json.gz')
            ds.scenes_dir = str(self.dataset.scenes_dir)
            ds.content_scenes = [scene]
            if self.semantic:
                self._add_semantic_sensor(cfg.habitat.simulator)
        annotated = None
        if self.semantic:
            # habitat.Env replaces the simulator's scene config with the first episode's own ("default").
            annotated = habitat.make_dataset(id_dataset=cfg.habitat.dataset.type, config=cfg.habitat.dataset)
            for episode in annotated.episodes:
                episode.scene_dataset_config = self.scene_dataset_config
        self.lab = habitat.Env(config=cfg, dataset=annotated)
        self._sim = self.lab.sim
        if self.semantic and self._sim.sim_config.sim_cfg.scene_dataset_config_file != self.scene_dataset_config:
            raise RuntimeError('The live simulator did not load the MP3D scene config: annotations would be misplaced')
        self._scene = str(self._sim.habitat_config.scene)
        if self.semantic:
            self._semantic_names = {}
            self._semantic_objects = self._read_semantic_objects(self._scene)
        self.lab.seed(cfg.habitat.seed)
        self.active = active_settings(self._sim)
        if any(self.contract['renderer'][k] != v for k, v in self.active['renderer'].items()):
            raise RuntimeError('Wrong active ASCENT renderer settings')
        for name in ('rgb', 'depth'):
            sensor = self.active['sensors'][name]
            expected = self.contract['sensors'][name + '_sensor']
            if (sensor['resolution'] != [expected['height'], expected['width']] or
                    sensor['hfov'] != expected['hfov'] or sensor['subtype'] != expected['sensor_subtype'] or
                    not np.allclose(sensor['position'], expected['position'], atol=1e-7, rtol=0) or
                    sensor['orientation'] != expected['orientation'] or sensor['gpu_transfer']):
                raise RuntimeError(f'Wrong active ASCENT camera: {name}')
        actual = self._sim.pathfinder.nav_mesh_settings
        for name, value in self.contract['navmesh'].items():
            attribute = name if name == 'include_static_objects' else 'agent_' + name
            if not np.isclose(getattr(actual, attribute), value, atol=1e-7, rtol=0):
                raise RuntimeError(f'Wrong active MP3D navmesh: {attribute}')

    def _add_semantic_sensor(self, sim):
        """Render instance ids beside Lab's RGB-D, through the depth camera's own mount and lens.

        The publisher's scene config only registers the annotation mesh: with
        ``default`` the ids are painted in the wrong frame, without an error.
        RGB, depth and the recomputed navmesh do not depend on it.
        """
        fields = import_module('habitat.config.default_structured_configs')
        sensors = sim.agents.main_agent.sim_sensors
        depth = sensors.depth_sensor
        sensor = import_module('omegaconf').OmegaConf.structured(fields.HabitatSimSemanticSensorConfig(
            height=depth.height, width=depth.width, hfov=depth.hfov, position=list(depth.position),
            orientation=list(depth.orientation), sensor_subtype=depth.sensor_subtype))
        sensors['semantic_sensor'] = sensor
        sim.scene_dataset = self.scene_dataset_config

    def navmesh_provenance(self):
        return dict(super().navmesh_provenance(), active=self.active)

    def reset_row(self, row):
        scene = self.dataset.scene_assets(row)[0]
        if self._scene != str(scene):
            self.close()
            self._open(row.scene_key)
        # Lab renumbers content rows; the legacy ID inside the JSON is not this index.
        selected = self.lab.episodes[int(row.episode_id.rsplit('/', 1)[1])]
        w, x, y, z = row.start_rotation_wxyz
        if (Path(selected.scene_id) != scene or selected.object_category != row.category or
                tuple(selected.start_position) != row.start_position or tuple(selected.start_rotation) != (x, y, z, w)):
            raise RuntimeError(f'Lab did not select the published start for {row.episode_id}')
        self.lab.current_episode = selected
        self.depth_hole_stats = dict.fromkeys(self.depth_hole_stats, 0)
        self.last_collision = None
        return self._frame(self.lab.reset())

    def step(self, action):
        obs = self.lab.step(action.name.lower())
        self.last_collision = bool(self._sim.previous_step_collided)
        return self._frame(obs)

    def _frame(self, obs):
        # The Lab base explorer and diagnostic top-down map are NOT policy inputs.
        sensors = {key: obs[key] for key in ('depth', 'gps', 'compass', 'heading', 'objectgoal')}
        rgb, metric, pose = self._observe(self._sim._prev_sim_obs)
        if not np.array_equal(rgb, obs['rgb']):
            raise RuntimeError('Target and frontier observations are not the same render')
        return rgb, metric, pose, sensors

    def close(self):
        if self.lab is not None:
            self.lab.close()
        self.lab = self._scene = self._sim = None
        self._semantic_objects = self.last_semantic = None


class AscentEnv(MP3DEnv):
    """Use the identical scorer and Lab pathfinder for preflight and scored steps."""

    def __init__(self, dataset, protocol, seed, *, ground_truth=None):
        super().__init__(dataset, protocol, seed, ground_truth=ground_truth,
                         simulator=LabSimulator(dataset, protocol, semantic=ground_truth is not None))

    @property
    def sensor_contract(self):
        return self._simulator.contract

    def _reset_simulator(self, row, seed):
        return self._simulator.reset_row(row)

    def _observation_from(self, frame):
        rgb, metric, pose, sensors = frame
        self._publish_ground_truth(rgb, metric, pose)
        return AscentObservation(rgb, metric, pose, self._camera, self._episode.target_category, self._steps, sensors)
