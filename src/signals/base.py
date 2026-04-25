"""Base signal interface and metadata container."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd


@dataclass
class SignalMetadata:
    """Traceability record for a generated signal."""

    signal_id: int
    signal_type: str
    seed: int
    params: Dict[str, Any] = field(default_factory=dict)
    generation_timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "signal_type": self.signal_type,
            "seed": self.seed,
            "params": self.params,
            "generation_timestamp": self.generation_timestamp,
        }


@dataclass
class Signal:
    """Container for a cross-sectional signal with metadata."""

    scores: pd.DataFrame  # index=dates, columns=tickers
    metadata: SignalMetadata

    @property
    def signal_id(self) -> int:
        return self.metadata.signal_id

    @property
    def signal_type(self) -> str:
        return self.metadata.signal_type
