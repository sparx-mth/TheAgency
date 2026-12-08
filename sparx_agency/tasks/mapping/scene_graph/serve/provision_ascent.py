"""Provision ASCENT's detector pair explicitly; serving never downloads a model."""
from __future__ import annotations

import argparse
from pathlib import Path

from sparx_agency.tasks.mapping.scene_graph.serve.provision_grounded_vlm import provision_model


SNAPSHOTS = {
    "dfine-xlarge-obj2coco": {"repo_id": "ustc-community/dfine-xlarge-obj2coco",
                             "revision": "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d"},
    "grounding-dino-tiny": {"repo_id": "IDEA-Research/grounding-dino-tiny",
                            "revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71"},
}
WEIGHT_DIGESTS = {"dfine": "19246b6d70c175d552752c8b7fac9b37516d8b14df2476a2cfd174837fc4df37",
                  "grounding_dino": "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home() / "models" / "objnav")
    parser.add_argument("--model", choices=tuple(SNAPSHOTS), action="append",
                        help="Only provision the named snapshot (repeatable); default: both")
    args = parser.parse_args(argv)
    for name in args.model or SNAPSHOTS:
        print(provision_model(args.output.expanduser() / name, SNAPSHOTS[name]), flush=True)


if __name__ == "__main__":
    main()
