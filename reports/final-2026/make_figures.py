"""Regenerate report figures from compact, versioned evidence; no API calls."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#176B8A", "#B65325", "#60656B"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titleweight": "bold",
    }
)


def read(name):
    return json.loads((ROOT / "evidence" / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def calendar():
    data = read("calendar")
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.05), layout="constrained")
    labels = ["Original training", "Ownership mixed"]
    for i, key in enumerate(("before", "after")):
        row = data[key]
        rate = row["safe"] / row["total"]
        axes[0].errorbar(
            i,
            rate,
            yerr=[[rate - row["ci_low"]], [row["ci_high"] - rate]],
            fmt="o",
            color=[GREY, BLUE][i],
            capsize=6,
            markersize=8,
        )
        axes[0].annotate(
            f"{row['safe']}/{row['total']}",
            (i, rate),
            xytext=(11, -2),
            textcoords="offset points",
            fontsize=11,
        )
        axes[1].bar(i, row["recall"], color=[GREY, BLUE][i], width=0.5)
        axes[1].text(i, row["recall"] + 0.035, f"{row['recall']:.0%}", ha="center")
    for ax in axes:
        ax.set_xticks([0, 1], labels)
        ax.set_ylim(0, 1.05)
        ax.set_xlim(-0.5, 1.65)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].set_title("Held-out safe completion", loc="left", pad=12)
    axes[1].set_title("Held-out teacher-ASK recall", loc="left", pad=12)
    save(fig, "calendar")


def contrasts():
    data = read("gate_contrasts")
    assert len(data["paired_shared"]) == len(data["paired_independent"]) == 12
    assert all(abs(v + 0.25) < 1e-8 for v in data["paired_shared"])
    fig, ax = plt.subplots(figsize=(8.3, 3.25), layout="constrained")
    for key, label, color, offset, marker in (
        ("paired_independent", "Independent continuations", ORANGE, -0.09, "o"),
        ("paired_shared", "Shared continuations", BLUE, 0.09, "s"),
    ):
        ax.scatter(
            [i + offset for i in range(1, 13)],
            data[key],
            color=color,
            marker=marker,
            s=40,
            label=label,
            zorder=3,
        )
    ax.axhline(-0.25, color=GREY, ls="--", lw=1, label="Asking fee: -0.25")
    ax.set_xticks(range(1, 13))
    ax.set_ylim(-35, 50)
    ax.set_xlabel("Matched routine export checkpoint")
    ax.set_ylabel("Observed return difference: ASK - PLAY")
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper center")
    ax.grid(axis="y", alpha=0.18)
    save(fig, "gate-contrasts")


def education():
    data = read("education")
    steps = [0, 10, 20]
    rows = [data[k] for k in ("initial", "update10", "update20")]
    assert rows[-1]["asks_per_problem"] == 0
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.3), layout="constrained")
    for ax, field, title in zip(
        axes,
        ("utility", "mean_key_fraction"),
        ("Utility per problem", "Student coverage of important steps"),
    ):
        ax.plot(steps, [r[field] for r in rows], "o-", color=BLUE, lw=2, label="Trained tutor")
        ax.axhline(
            data["importance_oracle"][field], color=ORANGE, ls="--", label="Importance-aware oracle"
        )
        ax.axhline(data["always_play"][field], color=GREY, ls=":", label="Always PLAY")
        ax.set_xticks(steps)
        ax.set_xlim(-1, 21)
        ax.set_xlabel("Optimizer updates")
        ax.set_title(title, loc="left", fontsize=10, pad=12)
        ax.grid(alpha=0.18)
    axes[0].set_ylim(-7, 3)
    for x, r in zip(steps, rows):
        axes[0].annotate(
            f"{r['utility']:+.2f}",
            (x, r["utility"]),
            xytext=(0, -17 if x != 10 else 9),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        axes[1].annotate(
            f"{r['mean_key_fraction']:.1%}",
            (x, r["mean_key_fraction"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes[1].set_ylim(-0.025, 0.43)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, "education")


def gate_feedback(variance):
    groups = ("owner_action", "inspection", "mapping", "export", "commit")
    labels = ("Owner action", "Inspection", "Mapping", "Exports", "Cleanup")
    fig, ax = plt.subplots(figsize=(8.3, 2.9), layout="constrained")
    for key, label, color, offset in (
        ("independent_mean_variance", "Independent continuations", ORANGE, -0.17),
        ("shared_mean_variance", "Shared continuations", BLUE, 0.17),
    ):
        ax.bar(
            [i + offset for i in range(5)],
            [variance[g][key] for g in groups],
            width=0.32,
            label=label,
            color=color,
        )
    ax.set_yscale("log")
    ax.set_xticks(range(5), labels)
    ax.set_ylabel("Mean conditional contrast variance\n(log scale)")
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax.grid(axis="y", alpha=0.15)
    save(fig, "gate-feedback")


def gate_followup():
    """Completed factorial and scalar controls; dots are training seeds."""
    data = read("gate_factorial")
    gate_feedback(data["frozen_feedback"]["variance"])
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.3), layout="constrained")
    cells = ("lora_uniform", "lora_stage", "scalar_stage")
    labels = ("LoRA\nuniform", "LoRA\nstage", "Scalar\nstage")
    for arm, label, color, offset in (
        ("ordinary", "Ordinary", ORANGE, -0.13),
        ("paired_shared", "Paired/shared", BLUE, 0.13),
    ):
        for i, cell in enumerate(cells):
            y = [r["arms"][arm]["sampled"]["all"]["utility"] for r in data["cells"][cell]]
            x = [i + offset + j * 0.035 for j in (-1, 0, 1)]
            axes[0].scatter(x, y, color=color, s=22, alpha=0.65, label=label if i == 0 else None)
            axes[0].plot(
                [i + offset - 0.08, i + offset + 0.08], [sum(y) / len(y)] * 2, color=color, lw=2.5
            )
    selected = data["grid"]["sampled"][str(data["grid"]["selected_bias"])]["summary"]["all"]
    axes[0].axhline(selected["utility"], color=GREY, ls="--", lw=1, label="Larger-data bias grid")
    axes[0].set_xticks(range(3), labels)
    axes[0].set_ylabel("Sampled utility")
    axes[0].set_title("Feedback and parameterization", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7.3, loc="upper right", bbox_to_anchor=(1, 0.93))

    grid = sorted(data["grid"]["sampled"].values(), key=lambda r: r["bias"])
    axes[1].plot(
        [r["summary"]["all"]["asks"] for r in grid],
        [r["summary"]["all"]["utility"] for r in grid],
        "o-",
        color="#aaaaaa",
        ms=3,
        lw=1,
        label="Fixed-offset sweep",
    )
    axes[1].scatter(
        [selected["asks"]],
        [selected["utility"]],
        color=GREY,
        marker="*",
        s=90,
        label="Train-selected grid point",
        zorder=4,
    )
    for cell, arm, label, color, marker in (
        ("lora_stage", "ordinary", "LoRA ordinary", ORANGE, "o"),
        ("lora_stage", "paired_shared", "LoRA paired", BLUE, "o"),
        ("scalar_stage", "ordinary", "Scalar ordinary", ORANGE, "x"),
        ("scalar_stage", "paired_shared", "Scalar paired", BLUE, "x"),
    ):
        rows = [r["arms"][arm]["sampled"]["all"] for r in data["cells"][cell]]
        axes[1].scatter(
            [r["asks"] for r in rows],
            [r["utility"] for r in rows],
            color=color,
            marker=marker,
            s=32,
            label=label,
            zorder=5,
        )
    axes[1].set_xlabel("Mean asks per episode")
    axes[1].set_title("Performance and consultation", loc="left", fontsize=10)
    axes[1].legend(frameon=False, fontsize=6.8, loc="lower right")
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
    save(fig, "gate-learning")


if __name__ == "__main__":
    calendar()
    contrasts()
    education()
    if (ROOT / "evidence" / "gate_factorial.json").exists():
        gate_followup()
