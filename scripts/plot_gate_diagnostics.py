"""Summarize a completed diagnostic; raw traces remain outside the repository."""

import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = json.loads((args.run / "runtime.json").read_text())
    contrasts = json.loads((args.run / "variance.json").read_text())
    if report["status"] != "success":
        raise ValueError("Only plot a completed run")
    args.out.mkdir(parents=True, exist_ok=True)
    groups = contrasts["groups"]
    labels = ("owner_action", "mapping", "inspection", "export", "commit")
    compact = {
        "backend": report["backend"],
        "seed": report["seed"],
        "source_commit": report["source_commit"],
        "state_bank_digest": report["state_bank_digest"],
        "repeats_per_method": report["repeats"],
        "states": report["state_count"],
        "spend": report.get("spend"),
        "variance": groups,
        "update_arms": {},
    }
    lines = [
        "# Frozen-feedback and fixed-state update diagnostic",
        "",
        f"Backend: {report['backend']}. Seed: {report['seed']}.",
        f"{report['state_count']} states; {report['repeats']} repetitions per method.",
        "",
        "## Conditional feedback variance",
        "",
        "| Stage | States | Independent variance | Shared variance | Shared lower |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in (*labels, "all"):
        g = groups[name]
        lines.append(
            f"| {name} | {g['checkpoints']} | {g['independent_mean_variance']:.4f} | "
            f"{g['shared_mean_variance']:.4f} | {g['shared_lower_variance']} |"
        )
    reliable = [r for r in contrasts["checkpoints"] if r["reference_sign"]]
    compact["sign_check"] = {
        "reference_sign_estimated_states": len(reliable),
        "uncertain_states": len(contrasts["checkpoints"]) - len(reliable),
        "mean_sign_disagreement": {
            c: mean(r["methods"][c]["sign_disagreement"] for r in reliable) if reliable else None
            for c in ("independent", "shared")
        },
        "caveat": "Disjoint reference/assessment replicates; reference is estimated, not oracle.",
    }
    lines += [
        "",
        "## Five-update fixed-state diagnostic",
        "",
        "| Gate | Split | Initial ASK | Final ASK | Mean absolute probability change | Fixed-value gain |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for arm, values in report["update_arms"].items():
        compact["update_arms"][arm] = {}
        for split in ("fit", "development"):
            initial = values["evaluations"][0][split]
            final = values["evaluations"][-1][split]
            compact["update_arms"][arm][split] = {
                "initial_ask": initial["mean_ask"],
                **{k: v for k, v in final.items() if k != "states"},
            }
            lines.append(
                f"| {arm} | {split} | {initial['mean_ask']:.4f} | {final['mean_ask']:.4f} | "
                f"{final['mean_absolute_probability_change']:.5f} | {final['fixed_value_gain']:+.5f} |"
            )
    lines += [
        "",
        "The state bank is stratified, not a representative sample of trajectory states.",
        "Calibration changes the initial policy. Gains are relative to each arm's own start.",
        "Fixed-value gain uses frozen continuations; it is not achieved episode utility.",
        "Development states have not contributed gradients or calibration, but are not a final test set.",
        "",
    ]
    (args.out / "summary.json").write_text(json.dumps(compact, indent=2) + "\n")
    (args.out / "summary.md").write_text("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    colors = {"independent": "#9a6b46", "shared": "#287a86"}
    for method, offset in (("independent", -0.18), ("shared", 0.18)):
        axes[0].bar(
            [i + offset for i in range(len(labels))],
            [groups[n][method + "_mean_variance"] for n in labels],
            width=0.34,
            label=method.title(),
            color=colors[method],
        )
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels([n.replace("_action", "").title() for n in labels], rotation=30)
    axes[0].set_ylabel("Mean within-state contrast variance")
    axes[0].set_title("Repeated ASK − PLAY feedback")
    axes[0].legend(frameon=False)
    for ax, split in zip(axes[1:], ("fit", "development")):
        for arm, color in (("original", "#9a6b46"), ("calibrated", "#287a86")):
            evaluations = report["update_arms"][arm]["evaluations"]
            ax.plot(
                range(len(evaluations)),
                [v[split]["fixed_value_gain"] for v in evaluations],
                "o-",
                label=arm.title(),
                color=color,
            )
        ax.axhline(0, color="0.6", linewidth=0.7)
        ax.set_title(split.title() + " states (15)")
        ax.set_xlabel("Optimizer update")
        ax.set_ylabel("Fixed-value gain from own initial policy")
        ax.legend(frameon=False)
    fig.suptitle("Qwen gate diagnostics" if "Qwen" in report["backend"] else report["backend"])
    fig.text(
        0.5,
        0.015,
        "30 stratified states × 32 paired repetitions per method. Fixed-value gains are not episode returns.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))
    fig.savefig(args.out / "gate-diagnostics.png", dpi=180)
    fig.savefig(args.out / "gate-diagnostics.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
