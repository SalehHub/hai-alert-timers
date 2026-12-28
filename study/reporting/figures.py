"""Generate the study figures from replay records."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from alert_timers import SEPARATE, SHARED, replay
from study.flags import primary_flags
from study.paths import OUT, RECORDS
from study.prepare import runs

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.4,
        "text.color": "#17252c",
        "axes.labelcolor": "#17252c",
        "axes.edgecolor": "#687780",
        "xtick.color": "#35444d",
        "ytick.color": "#35444d",
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.35,
        # Compression can produce different PDF bytes for the same plot across systems.
        "pdf.compression": 0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
    }
)
BLUE = "#00689d"
ORANGE = "#ad481a"
GREY = "#475665"
GRID = "#dce2e5"
WIDE = 160 / 25.4
NARROW = 76 / 25.4


def save(fig, dest, key):
    fig.savefig(
        dest / (key + ".pdf"),
        metadata={
            "CreationDate": None,
            "ModDate": None,
            "Creator": "Matplotlib",
            "Author": "Saleh Alzahrani",
            "Title": key.replace("-", " "),
        },
    )
    plt.close(fig)


def polish(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", c=GRID, lw=0.5)


def trace(dest):
    d = pd.read_csv(RECORDS / "events.csv")
    ev = d[(d.file == "21.03_test2") & (d.event == "A206")].iloc[0]
    y = primary_flags()[ev.file]
    t = np.flatnonzero(y)
    left = replay(t, y[t], SHARED, 300, "quiet")[0]
    right = replay(t, y[t], SEPARATE, 300, "quiet")[0]
    ticks = t - ev.begin
    view = (ticks >= -165) & (ticks < 60)
    fig, ax = plt.subplots(figsize=(WIDE, 2.04))
    fig.subplots_adjust(left=0.249, right=0.966, bottom=0.238, top=0.862)
    ax.set(xlim=(-165, 60), ylim=(-0.48, 3.55))
    ax.set_yticks(
        [3, 2, 1, 0], ["Water treatment flag", "Boiler flag", "Shared timer", "Separate timers"]
    )
    ax.set_xticks([-150, -120, -90, -60, -30, 0, 30, 60])
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8)
    ax.axvspan(0, 60, color="#e4eef3", zorder=-3)
    for i in [0, 1, 2, 3]:
        ax.axhline(i, lw=0.65, c="#b1bec5", zorder=-1)
    ax.axhline(1.5, lw=0.55, c="#81929d", ls=(0, (1.2, 2.3)))
    ax.axvline(0, lw=0.8, color=GREY, ls=(0, (3, 2)))
    ax.spines[["left", "top", "right"]].set_visible(False)
    for bit, row in ((4, 3), (1, 2)):
        for u, v in runs((y[ev.begin - 165 : ev.begin + 60] & bit) > 0):
            ax.broken_barh([(u - 165, v - u)], (row - 0.135, 0.27), color=GREY, lw=0)
    for source, row, marker, col in ((left, 1, "s", ORANGE), (right, 0, "o", BLUE)):
        mark = ticks[view & (source > 0)]
        ax.plot(
            mark,
            np.full_like(mark, row),
            marker,
            ms=5.8,
            color=col,
            markeredgewidth=0.4,
            markeredgecolor="white",
            ls="none",
            zorder=4,
        )
    for x, lab in [(-141, "−141 s"), (-47, "−47 s"), (30, "Attack begins at 0")]:
        ax.text(x, 3.64, lab, ha="center", va="bottom", fontsize=7.6)
    ax.annotate(
        "",
        xy=(15, 2.45),
        xytext=(-47, 2.45),
        arrowprops={"arrowstyle": "<->", "lw": 0.7, "shrinkA": 0, "shrinkB": 0, "color": GREY},
    )
    ax.text(-16, 2.49, "62 s", ha="center", va="bottom", fontsize=7.5)
    ax.scatter([15], [1], marker="x", s=24, lw=1.1, color=ORANGE, zorder=3)
    ax.text(20, 1.12, "Suppressed", ha="left", va="bottom", fontsize=7.15, color=ORANGE)
    ax.text(20, 0.12, "+15 s", ha="left", va="bottom", fontsize=7.4, color=BLUE)
    ax.text(-135, 1.09, "Water treatment", va="bottom", fontsize=7.3, color=ORANGE)
    ax.text(-135, 0.09, "Water treatment", va="bottom", fontsize=7.3, color=BLUE)
    ax.set_xlabel("Time relative to the start of attack A206 (seconds)")
    save(fig, dest, "notification-example")


def cumulative(dest):
    frame = pd.read_csv(OUT / "summary/paired.csv")
    fig, ax = plt.subplots(figsize=(NARROW, 2.12))
    fig.subplots_adjust(left=0.161, right=0.973, bottom=0.225, top=0.975)
    polish(ax)
    ax.set(xlim=(0, 67), ylim=(0, 154), xticks=range(0, 61, 10), yticks=[0, 30, 60, 90, 120, 150])
    ax.set_xlabel("Evaluation window (seconds)")
    ax.set_ylabel("Attacks")
    for field, lab, style, col in [
        ("raw_t_dt", "Flag", ":", GREY),
        ("proc_t_dt", "Separate", "-", BLUE),
        ("site_t_dt", "Shared", "--", ORANGE),
    ]:
        d = frame[field].to_numpy()
        n = np.cumsum(np.bincount(d[d >= 0] + 1, minlength=61))
        final = int(n[-1])
        ax.step(np.arange(61), n, where="post", label=lab, ls=style, lw=1.3, c=col)
        ax.text(61, final, str(final), fontsize=7.35, color=col, va="center", ha="left")
    ax.legend(
        loc="lower right", frameon=False, handlelength=1.85, borderaxespad=0.16, labelspacing=0.20
    )
    save(fig, dest, "warning-time")


def budgets(dest):
    data = pd.read_csv(OUT / "diagnostics/curves.csv")
    fig, (a, b) = plt.subplots(ncols=2, figsize=(WIDE, 2.50))
    fig.subplots_adjust(top=0.779, left=0.085, bottom=0.191, right=0.973, wspace=0.224)
    for ax in [a, b]:
        polish(ax)
    a.set_title("(a) All 198 attacks", loc="left", pad=6)
    b.set_title("(b) Later releases, 160 attacks", loc="left", pad=6)
    a.set(ylabel="Attacks covered", xlabel="Quiet period (seconds)", ylim=(41, 152))
    x = np.array([0, 1, 10, 60, 300, 900])
    a.set_xticks(np.log1p(x), [str(j) for j in x])
    a.set_xlim(-0.09, np.log1p(900) + 0.09)
    a.set_yticks([50, 75, 100, 125, 150])
    b.set(
        xlim=(320, 900),
        ylim=(44, 103),
        xticks=[350, 475, 627, 750, 900],
        yticks=[50, 60, 70, 80, 90, 100],
        xlabel="Limit outside attacks (messages)",
    )
    a.axvline(np.log1p(300), ls=(0, (2, 2)), color=GREY, lw=0.7)
    b.axvline(627, ls=(0, (2, 2)), color=GREY, lw=0.7)
    for name, c, sty, marker in [("shared", ORANGE, "--", "s"), ("separate", BLUE, "-", "o")]:
        f = data[(data.scope == "all") & (data.scheme == name)].sort_values("gap")
        a.step(np.log1p(f.gap), f.hit, where="post", color=c, ls=sty)
        v = int(f.loc[f.gap == 300, "hit"].iat[0])
        a.plot(np.log1p(300), v, marker, ms=4.1, c=c)
        a.annotate(
            str(v),
            xy=(np.log1p(300), v),
            xytext=(-4, 5 if name == "separate" else -11),
            textcoords="offset points",
            color=c,
            fontsize=7.7,
            ha="right",
        )
        g = data[(data.scope == "without_2007") & (data.scheme == name)]
        # For a given ceiling we show the largest attainable count below or at it.
        xmax = 900
        f = g[g.outside <= xmax].groupby("outside").hit.max().sort_index().cummax()
        b.step([*f.index, xmax], [*f.values, f.iloc[-1]], where="post", color=c, ls=sty)
        v = int(f[f.index <= 627].max())
        b.plot(627, v, marker, ms=4.1, c=c)
        b.annotate(
            str(v),
            xy=(627, v),
            xytext=(5, -10),
            ha="left",
            textcoords="offset points",
            color=c,
            fontsize=7.7,
        )
    handles = [
        Line2D([0], [0], ls=style, c=col, marker=mark, ms=3.8, label=label)
        for style, col, mark, label in [
            ("--", ORANGE, "s", "Shared timer"),
            ("-", BLUE, "o", "Separate timers"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.51, 1.008),
        handlelength=2.8,
        fontsize=8,
    )
    save(fig, dest, "quiet-periods")


def frontiers(dest):
    """Maximum ridge coverage under an outside-message ceiling, with equal grid sizes."""
    d = pd.read_csv(OUT / "diagnostics/frontiers.csv")
    d = d[d.metric == "outside"]
    fig, axes = plt.subplots(
        2, 2, figsize=(WIDE, 3.85), sharex=True, sharey="row", height_ratios=[1.35, 1]
    )
    fig.subplots_adjust(left=0.09, right=0.982, top=0.821, bottom=0.13, wspace=0.13, hspace=0.14)
    for j, (scope, caption) in enumerate(
        [("all", "(a) All four releases"), ("later", "(b) Later three releases")]
    ):
        a, b = axes[:, j]
        a.set_title(caption, loc="left", pad=4)
        for ax in [a, b]:
            polish(ax)
            ax.set(xlim=(0, 1730), xticks=[0, 400, 800, 1200, 1600])
        a.set(ylim=(-4, 122), yticks=[0, 30, 60, 90, 120])
        b.set(ylim=(-16, 24), yticks=[-10, 0, 10, 20], xlabel="Limit outside attacks (messages)")
        if not j:
            a.set_ylabel("Attacks covered")
            b.set_ylabel("Difference (attacks)")
        for pre in [0, 30]:
            data = d[(d.scope == scope) & (d.early == pre)]
            both = (data.shared_hit >= 0) & (data.separate_hit >= 0)
            if pre == 0:
                for name, style, color, label in [
                    ("shared_hit", "--", ORANGE, "Shared"),
                    ("separate_hit", "-", BLUE, "Separate"),
                ]:
                    sel = data[name] >= 0
                    a.step(
                        data.limit[sel],
                        data.loc[sel, name],
                        where="post",
                        ls=style,
                        c=color,
                        label=label,
                    )
            diff = data.separate_hit - data.shared_hit
            color, style, text = (
                ("#21405b", "-", "From label")
                if pre == 0
                else ("#a03c70", (0, (3, 1.6)), "From 30 s earlier")
            )
            b.step(
                data.limit[both],
                diff[both],
                where="post",
                color=color,
                ls=style,
                lw=1.15,
                label=text,
            )
        b.axhline(0, c="#62737c", lw=0.65, zorder=1)
        # Use the same post-step convention as the curves. A run ending at
        # budget b extends up to the next integer, excluding b + 1.
        strict = d[(d.scope == scope) & (d.early == 0)]
        leads = (strict.separate_hit >= 0) & (strict.shared_hit > strict.separate_hit)
        edges = np.flatnonzero(np.diff(np.r_[False, leads.to_numpy(), False]))
        for start, stop in edges.reshape(-1, 2):
            a.axvspan(start, stop, facecolor=ORANGE, alpha=0.12, zorder=0)
    lines = [*axes[0, 0].lines, *axes[1, 0].lines[:2]]
    fig.legend(
        handles=lines,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.522, 1.006),
        handlelength=2.3,
        frameon=False,
        columnspacing=1.6,
    )
    save(fig, dest, "message-limits")


def main():
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    trace(dest)
    cumulative(dest)
    budgets(dest)
    frontiers(dest)


if __name__ == "__main__":
    main()
