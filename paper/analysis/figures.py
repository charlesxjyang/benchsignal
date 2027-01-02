"""Figures for the paper. Vector PDF, light surface, one palette (blue, orange, neutral grays; blue ramp for magnitude)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Path_
from matplotlib.patheffects import withStroke

from .worldmap import ISO, equal_earth, outlines

BLUE, ORANGE, BAR = "#257de0", "#f47230", "#cfd3d9"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e4e4e4", "#b4b4b4"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list("orange", ["#ffffff", "#fde0d2", "#f9b08c", "#f47230", "#c04f14", "#7d3009"])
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


# where each country's label goes: longitude, latitude, and the offset in points of a label that does not fit inside the country
LABEL = {"CN": (103, 35, 0, 0), "US": (-99, 39, 0, 0), "BR": (-51, -10, 0, 0), "ID": (114, -1, 0, -12), "IN": (76, 17, -15, -11), "TR": (35, 39, 9, -13),
         "DE": (10, 51, 4, 14), "JP": (138, 37, 15, -4), "GB": (-2, 54, -16, 2), "IT": (12.5, 42.5, -10, -15)}


def vendor_map(fig, ax, shares, cmap, title: str) -> None:
    """Color each country in shares (in %) and print its value; all other countries stay gray."""
    norm, code = Normalize(0, 100), {ISO[c]: c for c in shares.index}
    for i, rings in outlines():
        c = code.get(i)
        shape = Path_.make_compound_path(*[Path_(equal_earth(r), closed=True) for r in rings])
        ax.add_patch(PathPatch(shape, facecolor=cmap(norm(shares[c])) if c else "#eceef0", edgecolor="#8a929b" if c else "white", lw=0.25, zorder=2 if c else 1))
    for c, v in shares.items():
        lon, lat, dx, dy = LABEL[c]
        outside = bool(dx or dy)
        ax.annotate(f"{v:.0f}%", equal_earth([[lon, lat]])[0], xytext=(dx, dy), textcoords="offset points", ha="center", va="center", fontsize=6.8, zorder=5,
                    color=INK if outside or norm(v) < 0.65 else "white", path_effects=[withStroke(linewidth=1.8, foreground="white")] if outside else [],
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": INK2, "shrinkA": 0, "shrinkB": 0} if outside else None)
    ax.set_xlim(-2.5, 2.75)
    ax.set_ylim(-1.02, 1.33)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    bar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, shrink=0.5, aspect=24)
    bar.outline.set_visible(False)
    bar.set_ticks([0, 50, 100], labels=["0%", "50%", "100%"])
    bar.ax.tick_params(labelsize=6.5, labelcolor=INK2)


def vendor_maps(reach, out: Path) -> None:
    """UV-Vis spectrophotometers: U.S. and Japanese vendors' share of vendor mentions by author country."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.3), gridspec_kw={"wspace": 0.02})
    vendor_map(fig, a, 100 * reach.US, RAMP, "(a) U.S. vendors")
    vendor_map(fig, b, 100 * reach.JP, ORANGES, "(b) Japanese vendors")
    save(fig, out, "vendor_maps")


def home(d, out: Path, top: int = 62) -> None:
    """One instrument class: domestic vendors' share at home against their global share, on even axes; the dashed line marks equal shares."""
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    ax.plot([0, top], [0, top], color=INK2, lw=1, ls=(0, (6, 4)), zorder=1)
    ax.annotate("Same share at home as globally", (0.66 * top, 0.66 * top), xytext=(2, -3), textcoords="offset points", rotation=45, rotation_mode="anchor",
                ha="center", va="top", fontsize=7.2, color=INK2)
    ax.scatter(100 * d.world, 100 * d.home, s=36, color=BLUE, edgecolor="white", lw=0.7, zorder=3)
    place = {"US": (-7, 0, "right"), "NL": (0, 11, "center"), "CN": (7, 0, "left"), "IT": (-5, 11, "left"), "KR": (-18, -15, "left"), "DE": (-10, 14, "left")}
    for c, r in d.iterrows():
        dx, dy, ha = place.get(c, (7, 0, "left"))
        ax.annotate(f"{NAME[c]}{chr(10) if c in ('CN', 'DE', 'KR') else ' '}{r.ratio:.1f}×", (100 * r.world, 100 * r.home), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=7.5, path_effects=[withStroke(linewidth=2.5, foreground="white")], zorder=4)
    ticks = range(0, top + 1, 10)
    ax.set_xticks(ticks, [f"{v}%" for v in ticks])
    ax.set_yticks(ticks, [f"{v}%" for v in ticks])
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    ax.tick_params(axis="y", labelcolor=INK2)
    ax.set_xlabel("Domestic vendors' global market share")
    ax.set_ylabel("Domestic vendors' market share at home")
    save(fig, out, "home_preference")
