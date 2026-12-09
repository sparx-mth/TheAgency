"""No internet, Torch or real weights needed to test the original-source contract."""
from dataclasses import replace
import hashlib
import json

import pytest

from sparx_agency.core.mapping.detection.ascent_releases import DFINE, GROUNDING_DINO
from sparx_agency.tasks.mapping.scene_graph.serve import provision_ascent as provision


@pytest.mark.parametrize("release,url", [
    (DFINE, "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_x_obj2coco.pth"),
    (GROUNDING_DINO, "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"),
])
def test_unknown_origin_refetched_once_from_exact_release(tmp_path, monkeypatch, release, url):
    content = b"original artifact bytes"
    release = replace(release, size=len(content), sha256=hashlib.sha256(content).hexdigest())
    path = tmp_path / release.filename
    path.write_bytes(content)  # matching bytes from an unknown source are not a download receipt
    calls = []

    def download(_store, uri, dest):
        calls.append(uri)
        dest.write_bytes(content)

    monkeypatch.setattr(provision.HttpArtifactStore, "download", download)
    for _ in range(2):
        assert provision.provision_checkpoint(tmp_path, release) == path
    assert calls == [url]
    record = path.with_suffix(".source.json")
    assert json.loads(record.read_text()) == release.receipt()

    record.write_text(json.dumps(dict(release.receipt(), url="https://example.org/" + path.name)))
    with pytest.raises(ValueError, match="download source"):
        provision.provision_checkpoint(tmp_path, release)
    record.write_text(json.dumps(release.receipt()))
    path.write_bytes(b"!" * len(content))
    with pytest.raises(ValueError, match="SHA-256"):
        provision.provision_checkpoint(tmp_path, release)
    assert calls == [url] and path.read_bytes() == b"!" * len(content)


def test_corrupt_response_is_never_installed(tmp_path, monkeypatch):
    release = replace(DFINE, size=1, sha256=hashlib.sha256(b"a").hexdigest())
    monkeypatch.setattr(provision.HttpArtifactStore, "download", lambda _, url, path: path.write_bytes(b"b"))
    with pytest.raises(ValueError, match="SHA-256"):
        provision.provision_checkpoint(tmp_path, release)
    assert not list(tmp_path.glob("*.pth")) and not list(tmp_path.glob("*.source.json"))


def test_legacy_cli_spelling_only_selects_a_release(tmp_path, monkeypatch):
    installed = []
    monkeypatch.setattr(provision, "provision_checkpoint", lambda root, release: installed.append(release))
    provision.main(["--output", str(tmp_path), "--weights-only", "--model", "grounding-dino-tiny"])
    assert installed == [GROUNDING_DINO]
