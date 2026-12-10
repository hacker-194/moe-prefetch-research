"""Configuration loading helpers; no hardware benchmarks are run here."""

from __future__ import annotations

import json
from pathlib import Path

from .criterion import MoEModel, ReferenceCompute


def load_models(config_dir: str | Path) -> dict[str, MoEModel]:
    directory = Path(config_dir)
    excluded = {"roofline.json", "measured-drive.json"}
    models: dict[str, MoEModel] = {}
    for path in sorted(directory.glob("*.json")):
        if path.name in excluded:
            continue
        try:
            models[path.stem] = MoEModel.from_json(path)
        except (KeyError, ValueError, json.JSONDecodeError):
            continue
    return models


def load_reference_compute(config_dir: str | Path) -> dict[str, ReferenceCompute]:
    data = json.loads((Path(config_dir) / "roofline.json").read_text(encoding="utf-8"))
    return {
        name: ReferenceCompute.from_dict(name, spec)
        for name, spec in data["devices"].items()
    }
