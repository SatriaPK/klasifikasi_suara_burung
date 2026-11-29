from __future__ import annotations

import json
from pathlib import Path

from .config import path_from


def best_bandpass_file(cfg: dict) -> Path:
    return path_from(cfg, "experiments_dir") / "bandpass_search" / "bandpass_best.json"


# Fungsi untuk menentukan band-pass yang benar-benar dipakai
def resolve_bandpass(cfg: dict) -> dict:
    bp = cfg["preprocess"]["bandpass"]
    eff = {
        "enabled": bool(bp.get("enabled", True)),
        "low_hz": bp.get("low_hz"),
        "high_hz": bp.get("high_hz"),
        "order": int(bp.get("order", 4)),
    }
    search = bp.get("search") or {}
    if search.get("enabled"):
        f = best_bandpass_file(cfg)
        if f.exists():
            best = json.loads(f.read_text(encoding="utf-8"))
            eff.update(enabled=best["enabled"], low_hz=best.get("low_hz"), high_hz=best.get("high_hz"))
    return eff


def bandpass_tag(bp: dict) -> str:
    if not bp["enabled"]:
        return "bp_none"
    return f"bp_{int(bp.get('low_hz') or 0)}_{int(bp.get('high_hz') or 0)}"


def tag_for(cfg: dict, search: bool = False) -> str:
    tag = bandpass_tag(resolve_bandpass(cfg))
    return tag + ("__search" if search else "")


def processed_dir(cfg: dict, search: bool = False) -> Path:
    return path_from(cfg, "processed_dir") / tag_for(cfg, search)


def features_dir(cfg: dict, search: bool = False) -> Path:
    return path_from(cfg, "features_dir") / tag_for(cfg, search)
