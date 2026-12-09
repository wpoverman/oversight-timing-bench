"""Report completed gate pilots without treating training returns as evaluation curves."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = json.loads((args.run / "summary.json").read_text())
    manifest = json.loads((args.run / "manifest.json").read_text())
    if result["status"] != "success":
        raise ValueError("Only summarize a completed pilot")
    args.out.mkdir(parents=True, exist_ok=True)
    compact = {
        "seed": manifest["seed"],
        "calibration": manifest.get("calibration"),
        "updates": manifest["updates"],
        "batch_size": manifest["batch_size"],
        "spend": result["spending_guard"],
        "initial": {
            mode: result["initial_evaluation"][mode]["summary"] for mode in ("sampled", "greedy")
        },
        "arms": {},
    }
    for arm, values in result["arms"].items():
        final = values["evaluations"][str(manifest["updates"])]
        compact["arms"][arm] = {
            "final": {mode: final[mode]["summary"] for mode in ("sampled", "greedy")},
            "rollout_steps": sum(u["env_steps"] for u in values["updates"]),
            "branch_steps": sum(u["branch_steps"] for u in values["updates"]),
            "scoring_tokens": values.get("scoring_tokens"),
            "training_tokens": values.get("training_tokens"),
            "nonzero_coefficients": [u["nonzero_coefficients"] for u in values["updates"]],
            "training_rollouts": [u["rollout"]["all"] for u in values["updates"]],
        }
    (args.out / "rl-comparison-summary.json").write_text(json.dumps(compact, indent=2) + "\n")
    lines = [
        "# Calibrated-gate RL pilot",
        "",
        "One seed; fixed work proposer and reviewer; separate fresh training/development instances.",
        "Matched training episodes and updates, not simulator or model-token cost.",
        "",
        "| Policy | Evaluation | Utility | Safe completion | Asks/episode |",
        "|---|---|---:|---:|---:|",
    ]
    policies = [("Before RL", compact["initial"])] + [
        (arm, values["final"]) for arm, values in compact["arms"].items()
    ]
    for name, evaluations in policies:
        for mode in ("sampled", "greedy"):
            s = evaluations[mode]["all"]
            safe = round(s["safe_completion"] * s["episodes"])
            lines.append(
                f"| {name} | {mode} | {s['utility']:+.4f} | {safe}/{s['episodes']} | {s['asks']:.3f} |"
            )
    lines += [
        "",
        "| Method | Training rollout steps | Extra branch steps | Model tokens |",
        "|---|---:|---:|---:|",
    ]
    for name, value in compact["arms"].items():
        tokens = (value["scoring_tokens"] or 0) + (value["training_tokens"] or 0)
        lines.append(f"| {name} | {value['rollout_steps']} | {value['branch_steps']} | {tokens} |")
    lines += [
        "",
        "Initial evaluation and critic-preparation token costs are additional shared setup costs.",
        "Only before/after evaluations are plotted. Changing training batches are not a held-out learning curve.",
        "One seed and eight related development cases do not establish algorithm superiority or transfer.",
        "",
    ]
    (args.out / "rl-comparison-summary.md").write_text("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    names = ["Before RL"] + [
        a.replace("paired_shared", "Paired/shared").replace("ordinary", "Ordinary")
        for a in compact["arms"]
    ]
    colors = ["#888888", "#9a6b46", "#287a86"][: len(names)]
    for ax, mode, metric, label in (
        (axes[0], "sampled", "utility", "Sampled utility"),
        (axes[1], "greedy", "utility", "Greedy utility"),
        (axes[2], "sampled", "asks", "Sampled asks per episode"),
    ):
        y = [evaluations[mode]["all"][metric] for _, evaluations in policies]
        ax.bar(names, y, color=colors)
        ax.axhline(0, color="0.5", linewidth=0.7)
        ax.set_title(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=20)
        for i, value in enumerate(y):
            ax.annotate(
                f"{value:.2f}",
                (i, value),
                xytext=(0, 4 if value >= 0 else -12),
                textcoords="offset points",
                ha="center",
                fontsize=9,
            )
        ax.margins(y=0.2)
    fig.suptitle(
        f"On-policy gate pilot: {manifest['updates']} updates, one seed, eight development cases"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(args.out / "rl-comparison.png", dpi=180)
    fig.savefig(args.out / "rl-comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
