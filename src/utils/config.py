from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_update(base: dict, new: dict) -> dict:
    """Gabungkan `new` ke `base` secara rekursif (dict digabung, nilai lain ditimpa)."""
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base", None)
    if base:
        base_path = Path(base)
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        cfg = deep_update(_read_yaml(base_path), cfg)
    return cfg


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def get_by_path(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


# Fungsi untuk menerapkan {dotted.path: value} ke salinan cfg.
def apply_overrides(cfg: dict, overrides: dict | None) -> dict:
    out = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        set_by_path(out, k, copy.deepcopy(v))
    return out


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "config.yaml"
    if not p.is_absolute():
        cand = Path.cwd() / p
        p = cand if cand.exists() else ROOT / p
    if not p.exists():
        raise FileNotFoundError(f"Config tidak ditemukan: {p}")
    cfg = _read_yaml(p)
    cfg["_root"] = str(ROOT)
    cfg["_config_path"] = str(p)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set harus berbentuk kunci=nilai, bukan: {item}")
        k, v = item.split("=", 1)
        set_by_path(cfg, k.strip(), yaml.safe_load(v))
    return cfg


# Fungsi untuk menghapus kunci internal (diawali underscore) dari config untuk disimpan/di-hash.
def public_cfg(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def config_hash(obj: Any) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path_from(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def abs_path(cfg: dict, p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(cfg["_root"]) / p


# Fungsi untuk mengubah path menjadi relatif terhadap root proyek (agar proyek bisa dipindah ke device lain).
def rel_path(cfg: dict, p: str | Path) -> str:
    p = Path(p)
    try:
        return p.resolve().relative_to(Path(cfg["_root"]).resolve()).as_posix()
    except ValueError:
        return str(p)
