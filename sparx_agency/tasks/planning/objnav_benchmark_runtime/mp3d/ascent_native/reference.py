"""Load the executable ASCENT release, not a second port of its changing internals.

The benchmark and model host each run in their own single-purpose interpreter.
No imports of Torch, Habitat or upstream code on the normal ObjectNav import path.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
from functools import lru_cache
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.core.mapping.detection.ascent_releases import ASCENT_COMMIT, RELEASES, bert_directory
from sparx_agency.core.mapping.detection.ascent_vocabulary import COCO, COCO_SCORE, GOALS, LABELS, OPEN_SCORE
from sparx_agency.core.mapping.detection.pigeon_classes import COCO_CLASSES


BUILD = 'py3.9_headless_bullet_linux_3d6d67d6deae4ab2472cc84df7a3cef1503f606d'
SIM_BINDING = '892f4d32c5eb67559811aa3e78739016298b06706c8ba2bd1ea2895de866528b'
POINTNAV_PATH = 'third_party/vlfm/data/pointnav_weights.pth'
TARGET_PROMPT = 'Seems like there is a target_object ahead.'
# Measured on the artifacts in README.md, the gitlinks and LAVIS 1.0.2's blip2_pretrain.yaml.
POLICY_WEIGHTS = {
    POINTNAV_PATH: 'ecb6f217fad7abed04dea5db36f1a88cf1d49e58943be4d283ba3de64c2ac2c2',
    'pretrained_weights/rednet_semmap_mp3d_40.pth': 'f94d1c62a73bc05690ae29200d3dbd033ff243e7ce91755d1cd928bde844f995',
    'pretrained_weights/resnet50_places365.pth.tar': '46529c86902bd0cfb0ea562a30b2850c28d2620d96282b3db9c318e1d774f6c5',
}
MODEL_WEIGHTS = {
    'mobile_sam.pt': '6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f',
    'ram_plus_swin_large_14m.pth': '497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d',
}
BLIP_WEIGHTS = {
    'blip2_pretrained.pth': 'f31f96e4a97ce9ac7a140ea1961b8a871822ae1cd0a23f0f1122fbefd70db9f0',
    'eva_vit_g.pth': '99d2bb36c6b52c94fe6e2e12373afb27de57ae81378c3d8c53bf0e83b0f4275f',
}
WIRE = {'encoding': 'OpenCV JPEG/base64 JSON', 'quality': 90, 'decoder': 'IMREAD_ANYCOLOR',
        'channel_reversals': 0, 'boxes': 'normalized xyxy -> float pixels'}


def checkout():
    value = os.environ.get('ASCENT_ROOT')
    if not value:
        raise RuntimeError('Set ASCENT_ROOT to the recursive Zeying-Gong/ascent checkout at 8f7bbf90')
    return Path(value).expanduser().resolve(strict=True)


def _git(folder, *args):
    return subprocess.check_output(['git', '--no-pager', '-C', str(folder), *args], text=True).strip()


def revisions(root):
    """Read pins from the commit tree, not the branch, directory names or README."""
    if _git(root, 'rev-parse', 'HEAD') != ASCENT_COMMIT:
        raise RuntimeError('Wrong ASCENT revision: expected 8f7bbf90')
    links = {}
    for line in _git(root, 'ls-tree', 'HEAD:third_party').splitlines():
        _, kind, sha, name = line.split()
        if kind == 'commit':
            links[name] = sha
    for path, expected in [(root, ASCENT_COMMIT)] + [(root / 'third_party' / k, v) for k, v in links.items()]:
        # ASCENT actually tracks Python bytecode. It is not a source modification.
        if (_git(path, 'rev-parse', 'HEAD') != expected or
                _git(path, 'diff', '--name-only', '--ignore-submodules=all', 'HEAD', '--', '.', ':(exclude)*.pyc')):
            raise RuntimeError(f'Expected unmodified {path.name}@{expected[:10]} (initialize pinned submodules)')
    return {'ascent': ASCENT_COMMIT, **links}


def verify_files(folder, expected):
    for name, digest in expected.items():
        path = folder / name
        if not path.is_file() or sha256_of(path) != digest:
            raise RuntimeError(f'Missing or changed ASCENT artifact: {path}')


def verify_model_files(root):
    torch = import_module('torch')
    for release in RELEASES.values():
        release.verify_bytes(root / 'pretrained_weights' / release.filename)
    verify_files(root / 'pretrained_weights', MODEL_WEIGHTS)
    verify_files(Path(torch.hub.get_dir()) / 'checkpoints', BLIP_WEIGHTS)
    # The release loads the literal name 'bert-base-uncased' relative to its working directory.
    bert_directory(root)


def versions():
    """Never silently substitute an installed stack for the one in the release."""
    import cv2

    torch, torchvision = import_module('torch'), import_module('torchvision')
    pins = {'opencv-python': '4.10.0.84', 'supervision': '0.25.1', 'salesforce-lavis': '1.0.2',
            'transformers': '4.37.0', 'yapf': '0.43.0', 'timm': '0.4.12', 'numpy': '1.26.4'}
    profile = os.environ.get('ASCENT_VALIDATION_PROFILE', 'release')
    if profile == 'release':
        pins.update(torch='2.1.0+cu118', torchvision='0.16.0+cu118', torchaudio='2.1.0+cu118')
    elif profile == 'sm120':  # Explicit diagnostic run on hardware unsupported by cu118.
        pins.update(torch='2.8.0+cu128', torchvision='0.23.0+cu128', torchaudio='2.8.0+cu128')
    else:
        raise ValueError('Unknown ASCENT_VALIDATION_PROFILE')
    actual = {name: metadata.version(name) for name in (*pins, 'open3d', 'Pillow')}
    drift = {k: (v, actual[k]) for k, v in pins.items() if actual[k] != v}
    if (drift or sys.version_info[:2] != (3, 9) or cv2.__version__ != '4.10.0' or
            (torch.__version__, torchvision.__version__) != (pins['torch'], pins['torchvision'])):
        raise RuntimeError(f'Wrong ASCENT runtime: need Python 3.9 and pinned packages; expected/actual: {drift}')
    return dict(actual, python=sys.version.split()[0], profile=profile, cuda=torch.version.cuda,
                opencv_runtime=cv2.__version__)


def simulator_receipt():
    habitat_sim = import_module('habitat_sim')
    habitat_sim_bindings = import_module('habitat_sim._ext.habitat_sim_bindings')
    prefix = Path(sys.prefix).resolve()
    record = prefix / 'conda-meta' / f'habitat-sim-0.3.1-{BUILD}.json'
    binary = Path(habitat_sim_bindings.__file__).resolve()
    if not record.is_file() or habitat_sim.__version__ != '0.3.1' or prefix not in binary.parents:
        raise RuntimeError(f'ASCENT requires habitat-sim 0.3.1 {BUILD} in the active interpreter')
    package = json.loads(record.read_text())
    digest = sha256_of(binary)
    if package['build'] != BUILD or digest != SIM_BINDING:
        raise RuntimeError(f'Wrong habitat-sim binary: {binary}')
    return dict(version=habitat_sim.__version__, build=BUILD, binary_sha256=digest,
                package_sha256=package.get('sha256'), executable=sys.executable)


@contextmanager
def source_context(root):
    """Resolve native imports, assets and client lockfiles without changing RPT's working directory."""
    original, paths = Path.cwd(), sys.path.copy()
    third = root / 'third_party'
    try:
        os.chdir(root)
        sys.path[:0] = [str(root), str(third / 'habitat-lab' / 'habitat-lab'),
                        str(third / 'habitat-lab' / 'habitat-baselines'), str(third / 'GroundingDINO'),
                        str(third / 'MobileSAM')]
        with redirect_stdout(sys.stderr):  # keep preflight stdout machine-readable
            yield
    finally:
        sys.path[:] = paths
        os.chdir(original)


def check_origins(root, names):
    for name in names:
        module = sys.modules[name]
        if not module.__file__ or root not in Path(module.__file__).resolve().parents:
            raise ImportError(f'{name} already loaded outside the pinned checkout: {module.__file__}')


def check_target_config(policy):
    """Reject drift in what Ascent_Policy.from_config consumes. Do not override the release."""
    expected = dict(coco_threshold=COCO_SCORE, non_coco_threshold=OPEN_SCORE, text_prompt=TARGET_PROMPT,
                    object_map_erosion_size=5, pointnav_policy_path=POINTNAV_PATH, depth_image_shape=[224, 224])
    changed = [key for key, value in expected.items() if policy.get(key) != value]
    if changed:
        raise RuntimeError('Unexpected ASCENT target settings: ' + ', '.join(changed))


@lru_cache(maxsize=1)
def load_reference(root):
    """Use the same config composition as ascent/run.py, including VLFM defaults."""
    receipt = dict(source=revisions(root), simulator=simulator_receipt(), packages=versions())
    verify_files(root, POLICY_WEIGHTS)
    with source_context(root):
        run = import_module('ascent.run')
        goal_names = import_module('vlfm.policy.habitat_policies').MP3D_ID_TO_NAME
        closed = import_module('vlfm.vlm.coco_classes').COCO_CLASSES
        check_origins(root, ('ascent.run', 'ascent.ascent_policy', 'ascent.map_controller', 'constants',
                             'vlfm.policy.habitat_policies', 'vlfm.vlm.coco_classes', 'ascent.pointnav_policy',
                             'ascent.mapping.object_point_cloud_map', 'model_api.server_wrapper_out', 'depth_camera_filtering',
                             'frontier_exploration', 'habitat', 'habitat_baselines'))
        run.register_hydra_plugin(run.HabitatBaselinesConfigPlugin)
        config = run.get_config('experiments/eval_ascent_mp3d.yaml')
        check_target_config(config.habitat_baselines.rl.policy.main_agent)
        # ascent_trainer.py:76-95, after composition. No extra cameras or transforms in this release.
        evaluation = config.habitat_baselines.eval
        if evaluation.extra_sim_sensors or config.habitat_baselines.rl.policy.main_agent.obs_transforms:
            raise RuntimeError('Unexpected ASCENT evaluation sensors or transforms')
        with run.read_write(config):
            config.habitat.dataset.split = evaluation.split
            if evaluation.video_option:
                config.habitat.simulator.debug_render = True
    if (list(GOALS.values()) != goal_names or tuple(closed) != COCO_CLASSES
            or set(COCO) != set(closed).intersection(LABELS)):
        raise RuntimeError('MP3D task-ID vocabulary differs from pinned VLFM')
    receipt.update(policy_weights=POLICY_WEIGHTS, seed=config.habitat.seed)
    return run.ascent_policy.Ascent_Policy, config, receipt
