"""MP3D simulator version fences, independent of the historical protocol reference."""
import importlib.metadata
import sys
from types import SimpleNamespace

import pytest

from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d import run


@pytest.mark.parametrize('package,module', [('0.2.4', '0.3.1'), ('0.3.1', '0.2.4'), ('0.2.4', '0.2.4')])
@pytest.mark.parametrize('flags', [['--preflight'], ['--shards', '2', '--shard-index', '1', '--resume']])
def test_required_sim_rejects_mismatch_before_loading_scenes(monkeypatch, package, module, flags):
    monkeypatch.setenv('MP3D_REQUIRED_SIM', '0.3.1')
    monkeypatch.setitem(sys.modules, 'habitat_sim', SimpleNamespace(__version__=module))
    installed = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, 'version', lambda name: package if name == 'habitat-sim' else installed(name))
    args = run.parser().parse_args(['--allow-shared-gpu', '--preset', 'ascent-multifloor', *flags])
    with pytest.raises(RuntimeError, match='Required habitat-sim'):
        run.prepare(args)


def test_resume_rejects_different_model_without_replacing_receipt(tmp_path):
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.supervise_visual import pin

    path = tmp_path / 'model.json'
    pin(path, {'digest': 'original'})
    pin(path, {'digest': 'original'})
    with pytest.raises(ValueError, match='Frozen identity'):
        pin(path, {'digest': 'changed'})
    pin(path, {'digest': 'original'})


def test_check_live_gpu_treatment():
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.supervise_visual import MODEL, check_config

    service = dict(device='cuda:0')
    visual = dict(mode='active', strategy='terminal', priors='none', allow_return=False, services=dict(rednet=service))
    method = dict(visual_multifloor=visual, llm_identity=dict(digest='real'), llm=dict(model=MODEL, num_ctx=8192),
                  detector=dict(metadata=dict(backend='ascent')), segmenter=dict(model='mobile_sam.pt'),
                  ground_truth_semantics=False, allow_stair_traversal=True)
    cfg = dict(method=method, protocol=dict(navmesh='agent'), runtime={'habitat-sim': '0.3.1'},
               seed=17, split='val', renderer='cuda gpu 0')
    check_config(cfg, True, 'real')
    with pytest.raises(ValueError):
        check_config(cfg, False, 'real')
    with pytest.raises(ValueError):
        check_config(cfg, True, 'other')
    service['device'] = 'cpu'
    with pytest.raises(ValueError, match='RedNet'):
        check_config(cfg, True, 'real')
