"""The manifest: a JSONL file listing audio clips, one per line, such as
{"id": "rec1_000", "audio": "/data/rec1.wav", "start": 0.0, "end": 10.0}.

Only "audio" is required. start and end are in seconds; leave them out to use the
whole file. A line can also be just a file path. If id is missing it is made from the
file name (plus the start time, when one is given).
"""

from __future__ import annotations

import json
import os
from typing import Iterator, Optional

def _stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]

def normalize_entry(audio, start=None, end=None, id=None, label=None) -> dict:
    """Build a manifest entry with an absolute audio path, start/end as floats or None,
    and an id (made from the file name if not given).

    label is optional: a class name, or a list of names for multi-label. Only
    fine-tuning uses it; pretraining ignores it.
    """
    audio = os.path.abspath(os.path.expanduser(str(audio)))
    start = None if start is None else float(start)
    end = None if end is None else float(end)
    if id is None or id == "":
        id = _stem(audio)
        if start is not None or end is not None:
            id = f"{id}_{int(round((start or 0.0) * 1000)):09d}"
    entry = {"id": str(id), "audio": audio, "start": start, "end": end}
    if label is not None:
        entry["label"] = label
    return entry

def _parse_line(line: str) -> Optional[dict]:
    line = line.strip()
    if not line:
        return None
    if line[0] == "{":
        obj = json.loads(line)
        return normalize_entry(obj["audio"], obj.get("start"), obj.get("end"),
                               obj.get("id"), obj.get("label"))
    return normalize_entry(line)

def iter_manifest(path: str) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            entry = _parse_line(line)
            if entry is not None:
                yield entry

def read_manifest(path: str) -> list:
    """Read a manifest into a list of entries, as normalize_entry builds them."""
    return list(iter_manifest(path))

def write_manifest(path: str, entries) -> str:
    """Write entries to a manifest file, leaving out empty start/end fields."""
    with open(path, "w") as f:
        for e in entries:
            obj = {"id": e["id"], "audio": e["audio"]}
            if e.get("start") is not None:
                obj["start"] = e["start"]
            if e.get("end") is not None:
                obj["end"] = e["end"]
            if e.get("label") is not None:
                obj["label"] = e["label"]
            f.write(json.dumps(obj) + "\n")
    return path
