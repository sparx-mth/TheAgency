"""Install a locally approved ASCENT artifact and pinned loader. No implicit trust or downloads."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.core.mapping.detection.ascent_releases import ASCENT_COMMIT, NATIVE_DIR
from sparx_agency.tasks.common.model_registry.download.verify import locked

FILENAME = "rednet_semmap_mp3d_40.pth"
SOURCE = "https://drive.google.com/file/d/1U0dS44DIPZ22nTjw0RfO431zV-lMPcvv"
REPOSITORY = "https://github.com/Zeying-Gong/ascent.git"
LOADER = "RedNet.RedNet_model"
PREPROCESSING = "rednet-rgbd-v1"
STAIR_CLASS = 17
PLACES = "resnet50_places365.pth.tar"
PLACES_COMMIT = "8a953ed56438726dc98bdef3796d042e7f1f171e"
TAXONOMY = "categories_places365.txt"


def receipt(size, digest):
    if (type(size) is not int or size <= 0 or not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)):
        raise ValueError("nonempty checkpoint and independently approved SHA-256 required")
    return dict(url=SOURCE, filename=FILENAME, bytes=size, sha256=digest, repository=REPOSITORY,
                commit=ASCENT_COMMIT, loader=LOADER, stair_class_id=STAIR_CLASS, preprocessing_version=PREPROCESSING)


def read_receipt(path):
    data = json.loads(Path(path).expanduser().read_text())
    if not isinstance(data, dict) or data != receipt(data.get("bytes"), data.get("sha256")):
        raise ValueError("invalid RedNet source receipt")
    return data


def verify_checkout(checkout):
    root = Path(checkout).expanduser().resolve()
    git = ["git", "-C", str(root)]
    if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != ASCENT_COMMIT
            or subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all"])):
        raise ValueError("expected clean ASCENT checkout at " + ASCENT_COMMIT)
    for rel in ("RedNet/RedNet_model.py", "RedNet/utils.py"):
        path = root / rel
        if (not path.is_file() or path.resolve() != path
                or subprocess.check_output(git + ["show", "HEAD:" + rel]) != path.read_bytes()):
            raise ValueError("untrusted RedNet loader: " + rel)
    return root


def verify_weights(path, approved):
    if (path.name != approved["filename"] or not path.is_file() or path.stat().st_size != approved["bytes"]
            or sha256_of(path) != approved["sha256"]):
        raise ValueError("RedNet filename, size or SHA-256 conflict: %s" % path)


def _categories(repo):
    submodule = repo / "third_party" / "places365"
    git = ["git", "-C", str(submodule)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != PLACES_COMMIT:
        raise ValueError("initialize the pinned ASCENT Places365 submodule")
    data = subprocess.check_output(git + ["show", "HEAD:" + TAXONOMY])
    if (submodule / TAXONOMY).read_bytes() != data:
        raise ValueError("Places365 taxonomy drift")
    return data


def _places_receipt(size, digest, taxonomy_digest):
    receipt(size, digest)
    return dict(filename=PLACES, bytes=size, sha256=digest, repository="https://github.com/CSAILVision/places365.git",
                url="http://places2.csail.mit.edu/models_places365/" + PLACES, commit=PLACES_COMMIT,
                taxonomy=TAXONOMY, taxonomy_sha256=taxonomy_digest, preprocessing_version="places365-rgb-v1")


def read_places(root):
    data = json.loads((root / "resnet50_places365.source.json").read_text())
    if data != _places_receipt(data["bytes"], data["sha256"], sha256_of(root / TAXONOMY)):
        raise ValueError("untrusted Places365 receipt")
    return data


def provision_places(weights, digest, source, native):
    weights = Path(weights).expanduser()
    dest, categories = native / PLACES, native / TAXONOMY
    record = native / "resnet50_places365.source.json"
    with locked(dest), TemporaryDirectory(dir=native) as scratch:
        names = Path(scratch) / TAXONOMY
        names.write_bytes(_categories(source))
        approved = _places_receipt(weights.stat().st_size, digest, sha256_of(names))
        verify_weights(weights, approved)
        if record.exists() and read_places(native) != approved:
            raise ValueError("conflicting Places365 approval")
        if categories.exists() and categories.read_bytes() != names.read_bytes():
            raise ValueError("conflicting Places365 taxonomy")
        if dest.exists():
            verify_weights(dest, approved)
        else:
            tmp = Path(scratch) / PLACES
            shutil.copyfile(weights, tmp)
            verify_weights(tmp, approved)
            tmp.rename(dest)
        if not categories.exists():
            names.rename(categories)
        if not record.exists():
            tmp = Path(scratch) / record.name
            tmp.write_text(json.dumps(approved, sort_keys=True, indent=2) + "\n")
            tmp.rename(record)


def provision(weights, checkout, expected_sha256, root, places_weights=None, places_expected_sha256=None):
    if (places_weights is None) != (places_expected_sha256 is None):
        raise ValueError("Places365 requires weights and an approved digest together")
    weights = Path(weights).expanduser()
    approved = receipt(weights.stat().st_size, expected_sha256)
    verify_weights(weights, approved)
    source = verify_checkout(checkout)
    native = Path(root).expanduser() / NATIVE_DIR
    native.mkdir(parents=True, exist_ok=True)
    dest, repo = native / FILENAME, native / "ascent"
    record = dest.with_suffix(".source.json")
    with locked(dest), TemporaryDirectory(dir=native) as scratch:
        if record.exists() and read_receipt(record) != approved:
            raise ValueError("conflicting local RedNet approval")
        if dest.exists():
            verify_weights(dest, approved)
        if not repo.exists():
            tree = Path(scratch) / "ascent"
            subprocess.run(["git", "clone", "-q", "--no-hardlinks", "--no-checkout", str(source), str(tree)], check=True)
            subprocess.run(["git", "-C", str(tree), "checkout", "-q", "--detach", ASCENT_COMMIT], check=True)
            verify_checkout(tree).rename(repo)
        verify_checkout(repo)
        if not dest.exists():
            tmp = Path(scratch) / FILENAME
            shutil.copyfile(weights, tmp)
            verify_weights(tmp, approved)
            tmp.rename(dest)
        if not record.exists():
            tmp = Path(scratch) / record.name
            tmp.write_text(json.dumps(approved, sort_keys=True, indent=2) + "\n")
            tmp.rename(record)
    if places_weights:
        provision_places(places_weights, places_expected_sha256, source, native)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--places-weights", type=Path)
    parser.add_argument("--places-expected-sha256")
    parser.add_argument("--root", type=Path, required=True, help="MODELS directory")
    print(provision(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
