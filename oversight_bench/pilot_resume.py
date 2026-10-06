"""Validate a completed parent run before restoring its optimizer and curriculum."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

COMPATIBLE_FIELDS = (
    "model",
    "rank",
    "seed",
    "batch_size",
    "learning_rate",
    "actions",
    "ask_budget",
    "oversight_regime",
    "thinking",
    "training_temperature",
    "evaluation_temperature",
    "max_output_tokens",
    "timing_version",
    "eval_episodes_per_checkpoint",
)
ADAPTER_FIELDS = ("version", "mode", "model", "summary_settings_sha256", "controller_instructions")


def load_resume(parent, expected_settings, resume_checkpoint=None):
    root = Path(parent)
    paths = {name: root / (name + ".json") for name in ("settings", "summary", "private_manifest")}
    settings, report, manifest = (json.loads(paths[name].read_text()) for name in paths)
    if report.get("session_closed") is not True or (
        resume_checkpoint is None and report.get("status") != "success"
    ):
        raise ValueError(
            "Continuation requires a successful, closed parent run or named checkpoint"
        )
    for field in COMPATIBLE_FIELDS:
        if settings.get(field) != expected_settings.get(field):
            raise ValueError(f"Continuation settings differ: {field}")
    for field in ADAPTER_FIELDS:
        if settings["observation_adapter"].get(field) != expected_settings[
            "observation_adapter"
        ].get(field):
            raise ValueError(f"Continuation observation settings differ: {field}")
    # Runner/CLI/cache plumbing can evolve; task dynamics and public projection must not.
    for name, digest in settings["sources_sha256"].items():
        if name not in (
            "migration_pilot.py",
            "__main__.py",
            "observation_adapter.py",
            "pilot_resume.py",
        ):
            if expected_settings["sources_sha256"].get(name) != digest:
                raise ValueError(f"Continuation task/projection source changed: {name}")
    rows = report["phases"]["train"]["episodes"]
    updates = report["updates"]
    if (
        (resume_checkpoint is None and len(rows) != settings["train_episodes"])
        or len(updates) != report["optimizer_steps"]
        or not updates
    ):
        raise ValueError("Parent run does not contain all expected training episodes/updates")
    by_id = {row["id"]: row for row in rows}
    update_ids = [eid for update in updates for eid in update["episodes"]]
    if len(by_id) != len(rows) or len(update_ids) != len(rows) or set(update_ids) != set(by_id):
        raise ValueError("Parent training episode/update provenance is inconsistent")
    baseline = report.get("initial_baseline", 0.0)
    baselines = [baseline]
    for update in updates:
        if not math.isclose(baseline, update["baseline"], abs_tol=1e-10):
            raise ValueError("Parent EMA baseline provenance is inconsistent")
        baseline = 0.9 * baseline + 0.1 * sum(
            by_id[eid]["metrics"]["utility"] for eid in update["episodes"]
        ) / len(update["episodes"])
        baselines.append(baseline)
    if not math.isfinite(baseline) or not math.isclose(
        report.get("final_baseline", baseline), baseline, abs_tol=1e-10
    ):
        raise ValueError("Parent final EMA baseline is invalid")
    recovery = None
    if resume_checkpoint is not None:
        matches = [
            c for c in report.get("evaluation_checkpoints", []) if c["phase"] == resume_checkpoint
        ]
        if len(matches) != 1:
            raise ValueError("Named recovery checkpoint is missing or ambiguous")
        point = matches[0]
        count = point["cumulative_optimizer_steps"] - settings.get("prior_optimizer_steps", 0)
        if not 0 < count <= len(updates):
            raise ValueError("Recovery checkpoint update count is invalid")
        retained_updates = updates[:count]
        retained_ids = [eid for u in retained_updates for eid in u["episodes"]]
        if retained_ids != [c["id"] for c in manifest["train"][: len(retained_ids)]]:
            raise ValueError("Recovery checkpoint differs from the frozen training order")
        if point["cumulative_train_episodes"] != settings.get("prior_train_episodes", 0) + len(
            retained_ids
        ):
            raise ValueError("Recovery checkpoint episode count is inconsistent")
        if not math.isclose(point["baseline"], baselines[count], abs_tol=1e-10):
            raise ValueError("Recovery checkpoint EMA is inconsistent")
        evaluation = report["phases"].get(resume_checkpoint, {}).get("episodes", [])
        if [r["id"] for r in evaluation] != [c["id"] for c in manifest["eval"]]:
            raise ValueError("Recovery requires a completed frozen evaluation at the checkpoint")
        remaining = manifest["train"][len(retained_ids) :]
        if len(remaining) != expected_settings["train_episodes"]:
            raise ValueError("Recovery train count must equal all remaining frozen training cases")
        recovery = {
            "phase": resume_checkpoint,
            "parent_status": report["status"],
            "retained_parent_episodes": len(retained_ids),
            "retained_parent_updates": count,
            "discarded_parent_episodes": len(rows) - len(retained_ids),
            "discarded_parent_updates": len(updates) - count,
        }
        updates = retained_updates
        rows = [by_id[eid] for eid in retained_ids]
        baseline = baselines[count]
        checkpoint = point["training_state"]
    else:
        remaining = None
        checkpoint = report["checkpoints"].get("final_training_state", "")
    if not checkpoint.startswith("tinker://") or "/weights/" not in checkpoint:
        raise ValueError("Parent has no resumable optimizer checkpoint")
    prior_episodes = settings.get("prior_train_episodes", 0) + len(rows)
    prior_updates = settings.get("prior_optimizer_steps", 0) + len(updates)
    next_offset = settings.get(
        "next_train_group_offset",
        settings.get("train_group_offset", 0) + settings["train_episodes"] // 2,
    )
    offset = settings.get("train_group_offset", 0) if recovery else next_offset
    return {
        "checkpoint": checkpoint,
        "initial_baseline": baseline,
        "prior_train_episodes": prior_episodes,
        "prior_optimizer_steps": prior_updates,
        "train_group_offset": offset,
        "next_train_group_offset": next_offset
        if recovery
        else offset + expected_settings["train_episodes"] // 2,
        "recovery": recovery,
        "remaining_train_manifest": remaining,
        "parent_artifact_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()
        },
        "manifest": manifest,
    }
