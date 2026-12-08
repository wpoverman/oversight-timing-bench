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


if __name__ == "__main__":
    calendar()
    contrasts()
    education()
