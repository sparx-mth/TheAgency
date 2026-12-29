"""Single-process diagnostic: --reference-run <run.json> plus normal MP3D arguments."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

from sparx_agency.core.inference.replay_client import ReplayError, create_replay
from sparx_agency.core.planning.object_search.frontier_views.scoring import frontier_probability
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError
from ..services import llm
from . import run


class ReplayAdapter:
    """Turn replay mismatches into fatal errors rather than service backoff."""

    def __init__(self, client):
        self.client = client

    def health(self):
        return self.client.health()

    def set_answer_scope(self, scope):
        self.client.set_answer_scope(scope)

    def answer_stats(self):
        return self.client.answer_stats()

    def chat_json(self, system, user, *, image_jpeg):
        try:
            return self.client.chat_json(system, user, image_jpeg=image_jpeg)
        except ReplayError as exc:
            raise ObjNavInternalError(str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--reference-run", required=True, type=Path)
    options, rest = parser.parse_known_args(argv)
    if os.getenv("LLM_ANSWERS_RECORD") or os.getenv("LLM_ANSWERS_REPLAY"):
        parser.error("Unset LLM_ANSWERS_RECORD and LLM_ANSWERS_REPLAY for strict replay")
    reference = options.reference_run.resolve(strict=True)
    original = run.build_policy

    def offline(config, *, expected_digest=None, **kwargs):
        return ReplayAdapter(
            create_replay(
                config, reference, expected_digest=expected_digest, validate_answer=frontier_probability
            )
        )

    def build(args, *a, **kw):
        if args.agent != "rpt" or getattr(args, "standard_inputs", False):
            raise ValueError("Strict replay requires a diagnostic RPT run")
        policy, info = original(args, *a, **kw)
        if not isinstance(policy.vlm_client, ReplayAdapter):
            raise RuntimeError("Replay client not installed")
        info.update(
            publishable=False,
            replay_reference=str(reference),
            llm_answers=policy.vlm_client.client.answers.describe(),
        )
        return policy, info

    with patch.object(llm, "create_vlm", offline), patch.object(run, "build_policy", build):
        return run.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
