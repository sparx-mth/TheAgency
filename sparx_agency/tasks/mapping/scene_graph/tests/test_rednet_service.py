"""No weights or torch. Exercise the real server, transport and locally pinned identity."""
import base64
import json
import threading

import numpy as np
import pytest

from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from sparx_agency.tasks.mapping.scene_graph.serve import provision_rednet as assets, rednet_contract as wire
from sparx_agency.tasks.mapping.scene_graph.serve.rednet_server import RedNetContext, _make_server
from sparx_agency.tasks.planning.objnav_benchmark_runtime.services.http_rednet import HttpRedNet


@pytest.fixture
def service(tmp_path):
    approved = assets.receipt(123, "a" * 64)
    path = tmp_path / "rednet.source.json"
    path.write_text(json.dumps(approved))
    frames = []

    def infer(rgb, depth):
        frames.append((rgb, depth))
        # The pinned wrapper already thresholds and returns one-based labels.
        labels = np.where(depth >= .8, rgb[:, :, 0], 1)
        return labels == assets.STAIR_CLASS

    ctx = RedNetContext(infer, "cpu", wire.metadata(approved))
    server = _make_server(ctx, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = HttpRedNet("http://127.0.0.1:%d" % server.server_port, path)
    try:
        yield client, ctx, frames
    finally:
        client.session.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_rgb_depth_and_drift(service):
    client, ctx, frames = service
    client.probe()
    assert len(frames) == 1 and client.last_receipt is None
    rgb = np.array([[[17, 20, 9], [16, 4, 17], [17, 0, 0]]], np.uint8)
    depth = np.array([[.8, .9, .79]], dtype=">f4")
    mask = client.stairs(6, rgb, depth)
    assert mask.tolist() == [[True, False, False]]
    assert np.array_equal(frames[-1][0], rgb) and np.array_equal(frames[-1][1], depth)
    assert client.last_receipt["step"] == 6
    ctx.identity["metadata"]["dtype"] = "float16"
    with pytest.raises(ObjNavInternalError) as err:
        client.stairs(7, rgb, depth)
    assert err.value.__cause__ is None and client.last_receipt is None
    with pytest.raises(ObjNavInternalError):
        client.health()


def test_bad_frame_has_a_recoverable_cause(service, monkeypatch):
    client, ctx, _ = service
    client.health()
    respond = ctx.respond
    monkeypatch.setattr(ctx, "respond", lambda path, body: dict(respond(path, body), step=99))
    with pytest.raises(ObjNavInternalError) as err:
        client.stairs(1, np.zeros((3, 4, 3), np.uint8), np.ones((3, 4), float))
    assert isinstance(err.value.__cause__, ValueError) and client.last_receipt is None


def test_wire_rejects_malformed_frames_and_masks():
    rgb, depth = np.zeros((2, 3, 3), np.uint8), np.full((2, 3), .25)
    body = wire.request(1, rgb, depth)
    assert base64.b64decode(body["depth_f32le_b64"]) == depth.astype("<f4").tobytes()
    for edits in ({"rgb_u8_b64": "==="}, {"depth_f32le_b64": "AAAA"}, {"step": 2}, {"w": True}, {"h": 0}):
        with pytest.raises(ValueError):
            wire.parse(dict(body, **edits))
    with pytest.raises(ValueError):
        wire.request(1, rgb, depth * np.nan)
    with pytest.raises(ValueError):
        wire.answer(dict(body, ms=0., peak_rss_mib=1., stairs_u8_b64=base64.b64encode(b"222222").decode()), body)


def test_missing_or_unapproved_bytes_fail_before_loading(tmp_path):
    path = tmp_path / assets.FILENAME
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.provision(path, tmp_path, "b" * 64, tmp_path)
    record = path.with_suffix(".source.json")
    assert not record.exists()
    record.write_text(json.dumps(dict(assets.receipt(1, "b" * 64), stair_class_id=16)))
    with pytest.raises(ValueError):
        assets.read_receipt(record)
