"""Native detector assets named by ASCENT's README and model_api at ASCENT_COMMIT.

D-FINE is linked directly. For Swin-T OGC the README links GroundingDINO;
its pinned README's installation command specifies the GitHub release below.
SHA-256 values were measured on those downloads, not supplied by ASCENT.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys

from sparx_agency.core.common.file_digest import sha256_of


ASCENT_COMMIT = "8f7bbf906c8433a47c4d2c46a268cd1258c4057c"
NATIVE_DIR = "native-vision"


@dataclass(frozen=True)
class Release:
    url: str
    sha256: str
    size: int
    checkout: str
    repository: str
    commit: str
    config: str

    @property
    def filename(self):
        return self.url.rsplit("/", 1)[1]

    def receipt(self):
        return {"url": self.url, "filename": self.filename, "sha256": self.sha256, "bytes": self.size,
                "repository": self.repository, "commit": self.commit, "config": self.config,
                "ascent_commit": ASCENT_COMMIT}

    def verify_bytes(self, path):
        if not path.is_file() or path.stat().st_size != self.size or sha256_of(path) != self.sha256:
            raise ValueError(f"Not the original ASCENT release {self.filename} (size/SHA-256): {path}")

    def verify_checkpoint(self, path):
        path = Path(path).expanduser()
        if path.name != self.filename:
            raise ValueError(f"ASCENT requires the original {self.filename}, not {path}")
        self.verify_bytes(path)
        record = path.with_suffix(".source.json")
        if not record.is_file() or json.loads(record.read_text()) != self.receipt():
            raise ValueError(f"Unverified download source for {path}; run provision_ascent")
        return path

    def verify_checkout(self, root):
        repo = (root / self.checkout).resolve()
        if not (repo / self.config).is_file():
            raise FileNotFoundError(f"Missing ASCENT model config {repo / self.config}; run provision_ascent")
        git = ["git", "-C", str(repo)]
        status = subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all"], text=True).splitlines()
        generated = {"?? groundingdino/version.py"} if self.checkout == "grounding" else set()
        if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != self.commit
                or set(status) - generated):
            raise ValueError(f"ASCENT requires the unmodified {self.repository}@{self.commit} in {repo}")
        return repo

    def import_loader(self, root, module_name):
        """Use the pinned checkout rather than a site-package or the workspace's own `src`."""
        repo = self.verify_checkout(root)
        package = module_name.partition(".")[0]
        loaded = sys.modules.get(package)
        if loaded is not None and repo not in Path(getattr(loaded, "__file__", "") or ".").resolve().parents:
            raise ImportError(f"{package} already imported from outside {repo}; use a dedicated detector process")
        sys.path.insert(0, str(repo))
        try:
            module = import_module(module_name)
        finally:
            sys.path.remove(str(repo))
        if not module.__file__ or repo not in Path(module.__file__).resolve().parents:
            raise ImportError(f"{module_name} was not loaded from {repo}")
        return module, repo / self.config


DFINE = Release(
    "https://github.com/Peterande/storage/releases/download/dfinev1.0/dfine_x_obj2coco.pth",
    "39361855c21f8c4757a9bb777a7ff134ae8aa110d0db67a374f081e44c2ce04b", 252140594,
    "dfine", "https://github.com/Peterande/D-FINE.git", "d6694750683b0c7e9f523ba6953d16f112a376ae",
    "configs/dfine/objects365/dfine_hgnetv2_x_obj2coco.yml")
GROUNDING_DINO = Release(
    "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
    "3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799", 693997677,
    "grounding", "https://github.com/IDEA-Research/GroundingDINO.git", "856dde20aee659246248e20734ef9ba5214f5e44",
    "groundingdino/config/GroundingDINO_SwinT_OGC.py")
RELEASES = {"dfine": DFINE, "grounding_dino": GROUNDING_DINO}

# The native Swin-T config names bert-base-uncased. The final learned BERT
# parameters come from GROUNDING_DINO itself; the tokenizer is not in the .pth.
BERT_REPO = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT_FILES = {
    "config.json": "7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20",
    "tokenizer_config.json": "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10",
    "tokenizer.json": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3",
}


def bert_directory(root):
    path = root / "bert-base-uncased"
    if not path.is_dir() or {p.name for p in path.iterdir() if p.is_file()} != set(BERT_FILES):
        raise ValueError(f"Expected the pinned local BERT tokenizer and bootstrap bundle in {path}; run provision_ascent")
    if any(sha256_of(path / name) != digest for name, digest in BERT_FILES.items()):
        raise ValueError(f"BERT bundle differs from {BERT_REPO}@{BERT_REVISION}: {path}")
    return path
