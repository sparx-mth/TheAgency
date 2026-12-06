"""Service entry point for an already-frozen campaign during a host driver update.

Deploy this file outside the scored source tree. The second argument is a private
library directory extracted from authenticated distro packages, not a driver installer.
No host configuration, score, policy, or device placement is changed.
"""
import os
from pathlib import Path
import subprocess
import sys


def smi():
    return subprocess.run(['/usr/bin/nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                          capture_output=True, text=True, timeout=15)


def matched_library(directory, version):
    directory = directory.resolve(strict=True)
    for soname, stem in (('libnvidia-ml.so.1', 'libnvidia-ml'), ('libcuda.so.1', 'libcuda'),
                         ('libEGL_nvidia.so.0', 'libEGL_nvidia')):
        target = (directory / soname).resolve(strict=True)
        if target != directory / f'{stem}.so.{version}':
            raise ValueError(f'{target} does not match the loaded NVIDIA module {version}')
    return str(directory)


def main(root, directory):
    src = (root / 'source').resolve(strict=True)
    if Path.cwd().resolve() != src:
        raise ValueError('launch only in the frozen source checkout')
    sys.path.insert(0, str(src))
    version = Path('/sys/module/nvidia/version').read_text().strip()
    probe = smi()
    if probe.returncode:
        if probe.returncode != 18:
            raise RuntimeError(probe.stderr or probe.stdout or f'GPU probe exited {probe.returncode}')
        lib = matched_library(directory, version)
        if os.environ.get('LD_LIBRARY_PATH') == lib:
            raise RuntimeError(f'GPU probe still failed with the {version} libraries: {probe.stdout} {probe.stderr}')
        # The dynamic loader reads this at exec, not when Python mutates os.environ.
        os.execve(sys.executable, [sys.executable, '-u', __file__, str(root), lib], dict(os.environ, LD_LIBRARY_PATH=lib))
    if probe.stdout.splitlines() != [version]:
        raise RuntimeError('GPU probe did not return the loaded driver version')
    from sparx_agency.tasks.planning.objnav_benchmark_runtime import full_val_weekend as queue
    if os.environ.get('LD_LIBRARY_PATH') == str(directory.resolve()):
        lib = matched_library(directory, version)
        original = queue.rt.environment

        def environment(src, tag, answers):
            return dict(original(src, tag, answers), LD_LIBRARY_PATH=lib)

        queue.rt.environment = environment  # only the supervisor process; workers still import the pinned sources
        print(f'Using private NVIDIA {version} user-space libraries for this campaign only', flush=True)
    else:
        print(f'Host NVIDIA {version} is coherent; no library override', flush=True)
    sys.argv = [__file__, str(root)]
    return queue.main()


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))
