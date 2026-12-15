"""Exercise launcher provisioning and ROS isolation without launching GPU workers."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize('already_installed', [False, True])
def test_launcher_provisions_complete_cpu_dependencies_and_removes_ros(tmp_path, already_installed):
    root = tmp_path / 'checkout'
    scripts = root / 'scripts'
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / 'scripts' / 'run_clustering_ablation.sh'
    launcher = scripts / source.name
    shutil.copyfile(source, launcher)
    venv = root / '.venv_ablation'
    (venv / 'bin').mkdir(parents=True)
    interpreter = venv / 'bin' / 'python'
    trace = tmp_path / 'trace.jsonl'
    installed = tmp_path / 'installed'
    if already_installed:
        installed.touch()
    interpreter.write_text(
        f'#!{sys.executable}\n'
        'import json, os, pathlib, sys\n'
        'args = sys.argv[1:]\n'
        'with open(os.environ["TEST_TRACE"], "a") as log:\n'
        '    log.write(json.dumps({"args": args, "pythonpath": os.environ.get("PYTHONPATH"), '
        '"ros": {k: v for k, v in os.environ.items() '
        'if k.startswith(("ROS_", "AMENT_", "COLCON_", "RMW_"))}}) + "\\n")\n'
        'installed = pathlib.Path(os.environ["TEST_INSTALLED"])\n'
        'if args[:1] == ["-c"]:\n'
        '    sys.exit(0 if installed.exists() else 1)\n'
        'if args[:3] == ["-m", "pip", "install"]:\n'
        '    installed.touch()\n',
        encoding='utf-8',
    )
    interpreter.chmod(0o755)
    env = dict(os.environ, ABLATION_VENV=str(venv), ABLATION_PYTHON='',
               TEST_TRACE=str(trace), TEST_INSTALLED=str(installed),
               PYTHONPATH='/opt/ros/example/lib/python/site-packages', ROS_VERSION='2',
               AMENT_PREFIX_PATH='/opt/ros/example', COLCON_PREFIX_PATH='/opt/ros/example',
               RMW_IMPLEMENTATION='test_ros_plugin')
    subprocess.run(['bash', str(launcher)], env=env, check=True, capture_output=True, timeout=30)
    calls = [json.loads(line) for line in trace.read_text().splitlines()]
    assert all(call['pythonpath'] == str(root) and not call['ros'] for call in calls)
    check = next(call['args'][1] for call in calls if call['args'][0] == '-c')
    for module in ('numpy', 'scipy', 'cv2', 'yaml', 'networkx', 'skimage', 'requests'):
        assert module in check.replace('import ', '').replace(' ', '').split(',')
    installs = [call['args'][3:] for call in calls if call['args'][:3] == ['-m', 'pip', 'install']]
    assert len(installs) == (0 if already_installed else 1)
    if installs:
        assert set(installs[0]) == {'numpy', 'scipy', 'opencv-python-headless', 'PyYAML',
                                   'networkx', 'scikit-image', 'requests', 'pytest'}
    executed = [Path(call['args'][1]).name for call in calls if call['args'][0] == '-u']
    assert executed == ['run_clustering_ablation.py', 'analyze_clustering_ablation.py']
