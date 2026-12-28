"""Navigation-specific schema checks and live probes for verified inference."""

from __future__ import annotations

from sparx_agency.core.inference.factory import create_client
from sparx_agency.core.inference.verified_client import VerifiedClient
from sparx_agency.core.inference.verified_client import (
    public_service_url as public_service_url,
)
from sparx_agency.core.planning.objnav.errors import ObjNavInternalError


def create_vlm(config, *, expected_digest=None, answers=None, exclusive=None) -> VerifiedLLMClient:
    from sparx_agency.core.planning.object_search.frontier_views.scoring import (
        frontier_probability,
    )

    client = create_client(config, answers=answers, validate_answer=frontier_probability, exclusive=exclusive)
    return VerifiedLLMClient(client, expected_digest=expected_digest)


class VerifiedLLMClient(VerifiedClient):
    error_type = ObjNavInternalError

    def probe(self):
        """Prove the server accepts an image and returns a valid frontier probability, without using replay."""
        import numpy as np

        from sparx_agency.core.planning.object_search.frontier_views.scoring import (
            ask_frontier,
            marked_view,
        )

        image = marked_view(np.zeros((96, 128, 3), dtype=np.uint8), (24, 16, 96, 80))
        answers, self.client.answers = getattr(self.client, "answers", None), None
        try:
            self.backend.check_vision()
            ask_frontier(self.client, "chair", [image])
        except (OSError, ValueError, RuntimeError) as exc:
            raise ObjNavInternalError(
                "Frontier VLM %r failed its image probe: %s" % (self.client.cfg.model, exc)
            ) from exc
        finally:
            self.client.answers = answers


class VerifiedRoomClient(VerifiedLLMClient):
    """Preflight the original room labeller and node oracle, never an image request."""

    def probe(self):
        from sparx_agency.core.mapping.topology.search_node_oracle import (
            ROOM,
            SearchContext,
            SearchNode,
            SearchNodeOracle,
            system_prompt,
        )

        nodes = (
            SearchNode(
                id=0,
                kind=ROOM,
                label="living_room",
                area_m2=20.0,
                frontier_clusters=1,
                here=True,
                objects=("couch",),
            ),
            SearchNode(id=1, kind=ROOM, label="unknown", area_m2=6.0, frontier_clusters=1, exits=1),
        )
        context = SearchContext(
            house="one living room entered; one unknown room; unexplored frontier reachable"
        )
        oracle = SearchNodeOracle(self.client)
        answers, self.client.answers = self.client.answers, None
        try:
            reply = oracle.ask(oracle.prompt("toilet", nodes, context), system_prompt(nodes, context))
            if oracle.score(reply, nodes) is None:
                raise ObjNavInternalError("Room oracle failed its text probe: %r" % (reply,))
            if not isinstance(self.client.chat_json("Reply with JSON only.", 'Return {"ok": true}.'), dict):
                raise ObjNavInternalError("Room labeller failed its text probe")
        finally:
            self.client.answers = answers
