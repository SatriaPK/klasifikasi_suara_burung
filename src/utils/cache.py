from __future__ import annotations

import json
from pathlib import Path

STAMP = ".stamp.json"


def read_stamp(out_dir: Path) -> dict:
    p = Path(out_dir) / STAMP
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def is_fresh(out_dir: Path, h: str, required: list[str]) -> bool:
    out_dir = Path(out_dir)
    if read_stamp(out_dir).get("hash") != h:
        return False
    return all((out_dir / r).exists() for r in required)


def write_stamp(out_dir: Path, h: str, **extra) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / STAMP).write_text(json.dumps({"hash": h, **extra}, indent=2), encoding="utf-8")
