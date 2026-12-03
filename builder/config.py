"""Canonical configuration and cached checkpoint discovery for LFM3-Omni-2B and LFM3-VL-2B Core AI."""

from __future__ import annotations

import json
import os
from pathlib import Path

OMNI_UPSTREAM_REPO = "LiquidAI/LFM3-Omni-2B"
OMNI_UPSTREAM_REV = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
OMNI_HF_RELEASE_REPO = "harshav/LFM3-Omni-2B-CoreAI"

VL_UPSTREAM_REPO = "LiquidAI/LFM3-VL-2B"
VL_UPSTREAM_REV = "23387beda43c60310348e83e25f78f33c3140d3a"
VL_HF_RELEASE_REPO = "harshav/LFM3-VL-2B-CoreAI"

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_OMNI_DIR = REPO_ROOT / "artifacts" / "omni"
ARTIFACTS_VL_DIR = REPO_ROOT / "artifacts" / "vl"
FIXTURES_OMNI_DIR = REPO_ROOT / "fixtures" / "omni"
FIXTURES_VL_DIR = REPO_ROOT / "fixtures" / "vl"


def _hub_roots() -> list[Path]:
    roots: list[Path] = []
    if os.environ.get("HF_HUB_CACHE"):
        roots.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    roots.extend(
        [
            Path("/Users/harsha/models/huggingface/hub"),
            Path.home() / ".cache/huggingface/hub",
        ]
    )
    return roots


def find_checkpoint_dir(repo_id: str, pinned_rev: str) -> Path:
    cache_name = "models--" + repo_id.replace("/", "--")
    for root in _hub_roots():
        snap_root = root / cache_name / "snapshots"
        pinned = snap_root / pinned_rev
        if (pinned / "model.safetensors").exists():
            return pinned
        if snap_root.is_dir():
            for child in sorted(snap_root.iterdir(), reverse=True):
                if (child / "model.safetensors").exists():
                    return child
    raise FileNotFoundError(
        f"Could not locate downloaded {repo_id} snapshot ({pinned_rev}). Set HF_HUB_CACHE."
    )


def find_omni_checkpoint() -> Path:
    return find_checkpoint_dir(OMNI_UPSTREAM_REPO, OMNI_UPSTREAM_REV)


def find_vl_checkpoint() -> Path:
    return find_checkpoint_dir(VL_UPSTREAM_REPO, VL_UPSTREAM_REV)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())
