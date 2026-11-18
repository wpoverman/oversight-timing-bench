"""Load committed fixtures derived from openly licensed public datasets.

Each file under data/attributed carries a "source" block with creators, URL or
DOI, license and modifications. data/attributed/ATTRIBUTION.md is the
human-readable notice; scripts/build_attributed_data.py regenerates the files.
"""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files

ALLOWED_LICENSES = ("CC-BY-4.0", "Apache-2.0")
DATA_FILES = (
    "git_branches.json",
    "home_appliances.json",
    "proposal_sections.json",
    "air_quality_flags.json",
)


@cache
def _load(name: str) -> str:
    if name not in DATA_FILES:
        raise ValueError("Unknown attributed data file: " + name)
    return files("oversight_bench").joinpath("data", "attributed", name).read_text("utf-8")


def load_attributed(name: str) -> dict:
    payload = json.loads(_load(name))
    datasets = payload.get("source", {}).get("datasets")
    if not datasets or not payload["source"].get("modifications"):
        raise ValueError(name + " lacks its source attribution block")
    for dataset in datasets:
        if dataset.get("license") not in ALLOWED_LICENSES or not dataset.get("creators"):
            raise ValueError(name + " uses a source without an allowed license and creators")
    return payload
