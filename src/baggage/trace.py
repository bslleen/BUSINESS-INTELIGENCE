"""Event trace: what the engine writes and what everything else reads.

One row per event (PLAN.md §5), with columns
    t (s), entity, id, event, flight, ref, x
plus a metadata dict (config, seed, layout, list of passengers and bags).

Formats:
    .parquet   events as a Parquet table; the metadata is stored as JSON in
               the file's schema metadata, so one file is self-contained.
    .json      {"meta": {...}, "events": [...]}; handy for small runs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COLUMNS = ["t", "entity", "id", "event", "flight", "ref", "x"]
_META_KEY = b"baggage_meta"


class TraceRecorder:
    """Collects events during a run (cheap appends, one DataFrame at the end)."""

    def __init__(self) -> None:
        self._rows: list[tuple] = []

    def record(self, t: float, entity: str, id: str, event: str,
               flight: str = "", ref: str | int = "", x: float = math.nan) -> None:
        self._rows.append((float(t), entity, id, event, flight, str(ref), float(x)))

    def __len__(self) -> int:
        return len(self._rows)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self._rows, columns=COLUMNS)
        return df.astype({"t": "float64", "x": "float64"})


@dataclass
class Trace:
    events: pd.DataFrame
    meta: dict

    # ----- convenience -----------------------------------------------------

    def of(self, entity: str, event: str | None = None) -> pd.DataFrame:
        """Events of one entity type (and optionally one event name)."""
        mask = self.events["entity"] == entity
        if event is not None:
            mask &= self.events["event"] == event
        return self.events[mask]

    @property
    def completed(self) -> bool:
        return bool(self.meta.get("completed", False))

    # ----- persistence -----------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pandas(self.events, preserve_index=False)
            metadata = dict(table.schema.metadata or {})
            metadata[_META_KEY] = json.dumps(self.meta).encode("utf-8")
            pq.write_table(table.replace_schema_metadata(metadata), path)
        elif path.suffix == ".json":
            events = self.events.astype(object).where(self.events.notna(), None)
            payload = {"meta": self.meta, "events": events.to_dict(orient="records")}
            path.write_text(json.dumps(payload), encoding="utf-8")
        else:
            raise ValueError(f"unsupported trace format {path.suffix!r}; use .parquet or .json")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        path = Path(path)
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            meta = json.loads(table.schema.metadata[_META_KEY])
            events = table.to_pandas()
        elif path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            meta = payload["meta"]
            events = pd.DataFrame(payload["events"], columns=COLUMNS)
        else:
            raise ValueError(f"unsupported trace format {path.suffix!r}; use .parquet or .json")
        events = events.astype({"t": "float64", "x": "float64"})
        return cls(events=events[COLUMNS], meta=meta)
