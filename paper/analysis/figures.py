"""Figures for the paper. Vector PDF, light surface, one palette (blue, orange, neutral grays; blue ramp for magnitude)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, BAR = "#257de0", "#f47230", "#cfd3d9"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e4e4e4", "#b4b4b4"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
NAME = {"US": "United States", "CN": "China", "GB": "United Kingdom", "DE": "Germany", "JP": "Japan", "FR": "France", "KR": "South Korea",
        "CH": "Switzerland", "ES": "Spain", "NL": "Netherlands", "AU": "Australia", "IT": "Italy", "IN": "India", "ID": "Indonesia",
        "BR": "Brazil", "TR": "Türkiye", "RU": "Russia", "CA": "Canada", "elsewhere": "All other countries",
        "SE": "Sweden", "TW": "Taiwan", "AT": "Austria", "BE": "Belgium", "DK": "Denmark", "IL": "Israel", "SG": "Singapore", "PL": "Poland", "IR": "Iran", "FI": "Finland", "CZ": "Czechia", "EG": "Egypt", "SA": "Saudi Arabia", "PK": "Pakistan"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def extractor(prev, shares, out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.6), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.12})
    d = prev.head(20).sort_values("ratio_all").reset_index(drop=True)
    y = np.arange(len(d))
    a.axvline(1, color=INK2, lw=1, ls=(0, (6, 4)))
    a.hlines(y, d.ratio_named, d.ratio_all, color=GRID, lw=2)
    a.scatter(d.ratio_all, y, s=30, color=ORANGE, edgecolor="white", lw=0.8, zorder=3, label="All papers using the class")
    a.scatter(d.ratio_named, y, s=30, color=BLUE, edgecolor="white", lw=0.8, zorder=3, label="Papers that also name a vendor")
    a.set_yticks(y, d.c)
    a.set_xscale("log")
    a.set_xticks([0.6, 0.8, 1, 1.5, 2], ["0.6", "0.8", "1", "1.5", "2"])
    a.minorticks_off()
    a.set_xlabel("Luna rate ÷ Haiku rate (log scale)")
    a.set_title("(a) How often each class is found")
    a.grid(axis="x")
    a.spines["left"].set_visible(False)
    a.legend(loc="upper center", bbox_to_anchor=(0.3, -0.13), ncol=1, handletextpad=0.2)
    b.plot([0, 100], [0, 100], color=INK2, lw=1, ls=(0, (6, 4)))
    b.scatter(100 * shares.h, 100 * shares.l, s=16, color=BLUE, alpha=0.65, edgecolor="white", lw=0.5)
    b.set_xlim(0, 101)
    b.set_ylim(0, 101)
    b.set_aspect("equal")
    b.yaxis.tick_right()
    b.yaxis.set_label_position("right")
    b.spines["left"].set_visible(False)
    b.spines["right"].set_visible(True)
    b.tick_params(axis="y", labelcolor=INK2)
    b.set_xlabel("Vendor share, Haiku papers (%)")
    b.set_ylabel("Vendor share, Luna papers (%)")
    b.set_title("(b) Vendor shares within a class")
    b.grid()
    w = shares.loc[shares["diff"].abs().idxmax()]
    b.annotate(f"{w.vendor},\n{w.c}", (100 * w.h, 100 * w.l), xytext=(50, 7), fontsize=6.8, color=INK2, va="center",
               arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    save(fig, out, "extractor_effect")


SHORT = {"Agricultural and Biological Sciences": "Agricultural & biological", "Environmental Science": "Environmental",
         "Biochemistry, Genetics and Molecular Biology": "Biochemistry & genetics", "Physics and Astronomy": "Physics & astronomy",
         "Materials Science": "Materials", "Immunology and Microbiology": "Immunology & microbiology",
         "Earth and Planetary Sciences": "Earth & planetary", "Pharmacology, Toxicology and Pharmaceutics": "Pharmacology & toxicology",
         "Chemical Engineering": "Chemical engineering"}


def heatmap(m, used, average, out: Path) -> None:
    """Share of papers using each class, by field, under bars of instruments and accessories per paper."""
    fields = used[m.columns].sort_values(ascending=False).index
    m, u = 100 * m[fields], used[fields]
    fig, (top, ax) = plt.subplots(2, 1, figsize=(6.5, 5.3), sharex=True, gridspec_kw={"height_ratios": [1, 4.6], "hspace": 0.03})
    top.bar(range(len(u)), u, width=0.62, color=[BLUE] + ["#cfd4da"] * (len(u) - 1))
    top.axhline(average, color=INK2, lw=0.8, ls=(0, (4, 3)))
    top.text(len(u) - 0.5, average + 0.25, f"average {average:.1f}", ha="right", va="bottom", fontsize=6.8, color=INK2)
    for i, v in enumerate(u):
        if v > average:
            top.text(i, v + 0.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8)
        else:
            top.text(i, v - 0.25, f"{v:.1f}", ha="center", va="top", fontsize=6.8)
    top.set_ylim(0, u.max() * 1.16)
    top.set_yticks([])
    top.spines["left"].set_visible(False)
    top.set_ylabel("Items used\nper paper", rotation=0, ha="right", va="center", labelpad=6)
    ax.imshow(np.sqrt(m.values), cmap=RAMP, aspect="auto", vmin=0, vmax=np.sqrt(50))
    top.xaxis.tick_top()
    top.set_xticks(range(len(fields)), [SHORT.get(f, f) for f in fields], rotation=38, ha="left", rotation_mode="anchor")
    top.tick_params(axis="x", labelcolor=INK, labeltop=True, labelbottom=False)
    top.tick_params(which="minor", length=0)
    ax.tick_params(axis="x", labeltop=False, labelbottom=False)
    ax.set_yticks(range(len(m)), m.index)
    ax.set_xticks(np.arange(-0.5, len(fields)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(m)), minor=True)
    ax.grid(which="minor", color="white", lw=1.6)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(len(m)):
        for j in range(len(fields)):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 0.95 else f"{v:.1f}", ha="center", va="center", fontsize=6.6,
                    color="white" if v > 17 else INK if v >= 2 else INK2)
    save(fig, out, "class_by_field")


def cryo(by, out: Path) -> None:
    """Biomedical papers using cryo-EM by country: the count, and the count per 10,000 biomedical papers."""
    d = by.sort_values("cryo").reset_index(drop=True)
    y, color = np.arange(len(d)), [BLUE if f in ("US", "CN") else "#cfd4da" for f in d.fc]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    a.barh(y, d.cryo, height=0.62, color=color)
    for i, v in enumerate(d.cryo):
        a.text(v + 9, i, f"{v:,.0f}", va="center", fontsize=7, color=INK2)
    a.set_yticks(y, [NAME[f] for f in d.fc])
    a.set_xlim(0, d.cryo.max() * 1.13)
    a.set_xlabel("Biomedical papers using cryo-EM")
    a.set_title("(a) Total output")
    b.barh(y, d.rate, height=0.62, color=color)
    b.errorbar(d.rate, y, xerr=[d.rate - d.lo, d.hi - d.rate], fmt="none", ecolor=INK2, elinewidth=0.8)
    for i, r in d.iterrows():
        b.text(r.hi + 1.5, i, f"{r.rate:.0f}", va="center", fontsize=7, color=INK2)
    b.set_xlim(0, d.hi.max() * 1.12)
    b.set_xlabel("Per 10,000 biomedical papers")
    b.set_title("(b) Rate")
    for ax in (a, b):
        ax.grid(axis="x")
    save(fig, out, "cryo_em")


def regions(split, out: Path) -> None:
    """UV-Vis spectrophotometers: whose makers laboratories in Asia-Pacific and EMEA name."""
    fig, ax = plt.subplots(figsize=(5.6, 1.45))
    order, y, left = ["APAC", "EMEA"], np.array([1, 0]), np.zeros(2)
    for key, color, lab in [("JP", ORANGE, "Japanese makers"), ("US", BLUE, "U.S. makers"), ("other", BAR, "Other makers")]:
        v = 100 * split.loc[order, key].values
        ax.barh(y, v, left=left, height=0.62, color=color, edgecolor="white", lw=1.6, label=lab)
        for yi, x0, vi in zip(y, left, v):
            ax.text(x0 + vi / 2, yi, f"{vi:.0f}%", ha="center", va="center", fontsize=8, color="white" if color == BLUE else INK)
        left += v
    ax.set_yticks(y, ["Asia-Pacific\n(outside Japan)", "EMEA"])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Vendor mentions for UV–Vis spectrophotometers (%)")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncol=3, handlelength=0.9, handletextpad=0.4, columnspacing=1.4, borderpad=0.1)
    save(fig, out, "regions")


def home(d, out: Path) -> None:
    d = d.sort_values("adj_home").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    y = np.arange(len(d))
    ax.hlines(y, 100 * d.expected, 100 * d.adj_home, color=GRID, lw=3)
    ax.scatter(100 * d.expected, y, s=36, color="#8a929b", edgecolor="white", lw=0.8, zorder=3, label="Expected from vendor choices elsewhere, same instrument mix")
    ax.scatter(100 * d.adj_home, y, s=36, color=BLUE, edgecolor="white", lw=0.8, zorder=3, label="Papers from the vendor's home country")
    for i, r in d.iterrows():
        ax.text(100 * r.adj_home + 1.3, i, f"{r.multiple:.1f}×", va="center", fontsize=7.2, color=INK2)
    ax.set_yticks(y, [NAME[c] for c in d.country])
    ax.set_xlabel("Domestic vendors' share of vendor mentions (%)")
    ax.set_xlim(0, 72)
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.2), ncol=2, handletextpad=0.2, columnspacing=1.2)
    save(fig, out, "home_preference")
