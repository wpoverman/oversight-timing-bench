"""Evaluator artifact I/O; the sandbox itself never imports this module."""
from __future__ import annotations
import json
from pathlib import Path
from .schema import canonical


def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_jsonl(path, values):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w') as f:
        for value in values:
            f.write(canonical(value) + '\n')


def read_jsonl(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
