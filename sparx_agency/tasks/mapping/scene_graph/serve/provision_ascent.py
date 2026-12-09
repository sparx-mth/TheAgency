"""Provision ASCENT's original release files under MODELS/native-vision; never run by inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from sparx_agency.core.mapping.detection.ascent_releases import (
    BERT_FILES, BERT_REPO, BERT_REVISION, GROUNDING_DINO, NATIVE_DIR, RELEASES, bert_directory)
from sparx_agency.tasks.common.model_registry.download.http import HttpArtifactStore
from sparx_agency.tasks.common.model_registry.download.verify import locked


# CLI compatibility only: neither spelling is ever used as a model Hub ID.
_ALIASES = {"dfine-xlarge-obj2coco": "dfine", "grounding-dino-tiny": "grounding_dino"}


def provision_checkpoint(root, release):
    """Never bless an unknown download source just because the local bytes match."""
    path = root / release.filename
    record = path.with_suffix(".source.json")
    with locked(path):
        if record.exists():
            if json.loads(record.read_text()) != release.receipt():
                raise ValueError(f"Conflicting download source for {path}; file and receipt left untouched")
            if path.exists():
                release.verify_bytes(path)
                return path
        if path.exists():
            release.verify_bytes(path)  # leave a conflicting local file untouched
        with TemporaryDirectory(dir=root) as scratch:
            downloaded = Path(scratch) / path.name
            HttpArtifactStore().download(release.url, downloaded)
            release.verify_bytes(downloaded)
            receipt = Path(scratch) / record.name
            receipt.write_text(json.dumps(release.receipt(), indent=2, sort_keys=True) + "\n")
            downloaded.replace(path)
            receipt.replace(record)
    return path


def provision_loader(root, release):
    repo = root / release.checkout
    with locked(repo):
        if not repo.exists():
            with TemporaryDirectory(dir=root) as scratch:
                tree = Path(scratch) / release.checkout
                subprocess.run(["git", "init", "-q", str(tree)], check=True)
                git = ["git", "-C", str(tree)]
                subprocess.run(git + ["fetch", "-q", "--depth=1", release.repository, release.commit], check=True)
                subprocess.run(git + ["checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
                release.verify_checkout(tree.parent).rename(repo)
        return release.verify_checkout(root)


def provision_bert(root):
    # Auxiliary language-model constructor/tokenizer only, never either detector.
    dest = root / "bert-base-uncased"
    with locked(dest):
        if not dest.exists():
            from huggingface_hub import snapshot_download

            with TemporaryDirectory(dir=root) as scratch:
                snapshot_download(BERT_REPO, revision=BERT_REVISION, local_dir=str(Path(scratch) / dest.name),
                                  allow_patterns=list(BERT_FILES), token=False)
                bert_directory(Path(scratch)).rename(dest)
        return bert_directory(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=os.environ.get("MODELS") or Path.home() / "models" / "objnav")
    parser.add_argument("--model", type=lambda name: _ALIASES.get(name, name), choices=tuple(RELEASES),
                        action="append", help="Select one detector; default: both")
    parser.add_argument("--weights-only", action="store_true", help="Skip the native source trees and BERT bootstrap")
    args = parser.parse_args(argv)
    root = args.output.expanduser() / NATIVE_DIR
    for name in args.model or RELEASES:
        release = RELEASES[name]
        print(provision_checkpoint(root, release), release.sha256, flush=True)
        if not args.weights_only:
            print(provision_loader(root, release), release.commit, flush=True)
            if release == GROUNDING_DINO:
                print(provision_bert(root), BERT_REVISION, flush=True)


if __name__ == "__main__":
    main()
