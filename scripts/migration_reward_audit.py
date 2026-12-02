#!/usr/bin/env python3
"""Run the migration reward audit without model or API calls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oversight_bench.actor_pilot import PilotConfig  # noqa: E402
from oversight_bench.migration_reward_audit import migration_reward_audit  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--invalid-penalty", type=float, default=60.0)
    parser.add_argument("--non-completion-penalty", type=float, default=60.0)
    args = parser.parse_args(argv)
    report = migration_reward_audit(
        PilotConfig(
            domain="migration",
            invalid_penalty=args.invalid_penalty,
            non_completion_penalty=args.non_completion_penalty,
        )
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
