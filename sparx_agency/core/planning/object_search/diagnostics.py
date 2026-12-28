"""Named component snapshots for episode reports."""
from typing import Optional, Protocol


class DiagnosticsProvider(Protocol):
    def diagnostics(self) -> object:
        """Return a JSON-compatible snapshot."""
        ...


def collect_diagnostics(**providers: Optional[DiagnosticsProvider]) -> dict[str, object]:
    """Keep absent components as null and let provider errors reach the caller."""
    return {key: provider.diagnostics() if provider is not None else None
            for key, provider in providers.items()}
