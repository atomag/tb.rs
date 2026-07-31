#!/usr/bin/env python3
"""Generate the paper's figures (PDF).

Data provenance: impl_paper/DATA.md (measured 2026-07-31, Apple M4 Max,
single thread both sides). Color scheme (validated for CVD safety):
dark red = this work, blue = reference tblite.
"""
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OURS = "#9e2b25"    # this work (dark red)
REF = "#2a78d6"     # reference tblite (blue)
INK = "#000000"
MUTED = "#000000"
GRID = "#e6e6e2"

plt.rcParams.update({
    "font.size": 8.5,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial"],
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})

HERE = Path(__file__).parent

# ---------------------------------------------------------------- figure 1
# Numerical equivalence: |dE| and max |dgrad| per molecular system.
mol = [
    ("KMnO$_4$ (6)", 1.07e-14, 1.19e-10),
    ("MB16-43 07 (16)", 7.11e-15, 7.43e-16),
    ("caffeine$\\times$6 (144)", 5.68e-14, 1.56e-11),
    ("caffeine$\\times$8 (192)", 1e-16, 1.34e-11),  # measured 0.0; drawn at axis floor
    ("caffeine$\\times$12 (288)", 1.71e-13, 1.62e-9),
]
C8_EXACT_IDX = 3

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1), sharey=True)
labels = [m[0] for m in mol]
y = range(len(mol))
for ax, col, title, gate in (
    (axes[0], 1, "Total energy  $|\\Delta E|$  (Hartree)", 1e-9),
    (axes[1], 2, "Gradient  max $|\\Delta g|$  (Hartree/$a_0$)", None),
):
    vals = [m[col] for m in mol]
    ax.hlines(y, 1e-17, vals, color=GRID, lw=0.8, zorder=1)
    ax.scatter(vals, y, s=26, color=OURS, zorder=3)
    if col == 1:
        ax.scatter(vals[C8_EXACT_IDX], C8_EXACT_IDX, s=26, facecolor="white",
                   edgecolor=OURS, lw=1.1, zorder=4)
        ax.annotate("exact 0", (vals[C8_EXACT_IDX], C8_EXACT_IDX),
                    textcoords="offset points", xytext=(6, -3),
                    fontsize=7, color=MUTED)
    if gate:
        ax.axvline(gate, color=MUTED, lw=0.7, ls=(0, (4, 3)))
        ax.text(gate * 0.5, -0.25, "parity gate", fontsize=7,
                color=MUTED, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 1e-7)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_yticks(list(y), labels)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(HERE / "fig_equivalence.pdf")
plt.close(fig)

# ---------------------------------------------------------------- figure 2
# Eigensolver stage times at n=792, standard route vs cached congruence.
stages = [
    ("reduction", 56.4, 3.4),
    ("back-transform", 22.4, 3.2),
    ("full generalized\neigensolve", 170.0, 107.0),
]
fig, ax = plt.subplots(figsize=(4.2, 1.9))
y = range(len(stages))
h = 0.36
ax.barh([i - h / 2 for i in y], [s[1] for s in stages], h * 0.92, color=REF,
        label="standard route")
ax.barh([i + h / 2 for i in y], [s[2] for s in stages], h * 0.92, color=OURS,
        label="cached congruence")
for i, (_, before, after) in enumerate(stages):
    fmt = lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}"
    ax.text(before + 3, i - h / 2, fmt(before), va="center", fontsize=7,
            color=INK)
    ax.text(after + 3, i + h / 2, fmt(after), va="center", fontsize=7,
            color=INK)
ax.set_yticks(list(y), [s[0] for s in stages], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("time per SCC iteration (ms)", fontsize=8)
ax.set_xlim(0, 195)
ax.legend(frameon=False, fontsize=7, loc="upper right")
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "fig_solver.pdf")
plt.close(fig)

# ---------------------------------------------------------------- figure 3
# Periodic speed: paired bars, wall time; per-iteration panel.
per = [
    ("TiO$_2$ rutile", 0.0568, 0.1857, 17, 31),
    ("LaCl$_3$", 0.0455, 0.1703, 25, 27),
    ("MnO$_2$", 0.0646, 0.2018, 19, 27),
    ("NaCoO$_2$", 0.1366, 0.3770, 55, 77),
    ("Fe$_3$O$_4$ (spin)", 0.2205, 0.6329, 80, 87),
]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
names = [p[0] for p in per]
x = range(len(per))
w = 0.38
for ax, ridx, fidx, ylab in (
    (axes[0], 1, 2, "wall time (s)"),
    (axes[1], None, None, "SCC iteration time (ms)"),
):
    if ridx:
        rv = [p[ridx] for p in per]
        fv = [p[fidx] for p in per]
    else:
        rv = [1e3 * p[1] / p[3] for p in per]
        fv = [1e3 * p[2] / p[4] for p in per]
    ax.bar([i - w / 2 for i in x], fv, w * 0.92, color=REF,
           label="tblite (reference)")
    ax.bar([i + w / 2 for i in x], rv, w * 0.92, color=OURS,
           label="this work")
    for i, (r, f) in enumerate(zip(rv, fv)):
        ax.text(i, max(r, f) * 1.03, f"{f / r:.1f}$\\times$", ha="center",
                fontsize=7, color=INK)
    ax.set_xticks(list(x), names, fontsize=7, rotation=18, ha="right")
    ax.set_ylabel(ylab)
    ax.margins(y=0.15)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "fig_periodic.pdf")
plt.close(fig)

# ---------------------------------------------------------------- figure 4
# Periodic energy agreement before/after the Wigner-Seitz correction.
ws = [
    ("TiO$_2$ rutile", 3.55e-15, 5.40e-2),
    ("LaCl$_3$", 3.55e-15, 8.59e-5),
    ("Fe$_3$O$_4$", 1.42e-14, 9.37e-5),
]
fig, ax = plt.subplots(figsize=(3.4, 2.2))
y = range(len(ws))
before = [wsx[1] for wsx in ws]
after = [wsx[2] for wsx in ws]
for i, (b, a) in enumerate(zip(before, after)):
    ax.plot([b, a], [i, i], color=GRID, lw=1.1, zorder=1)
ax.scatter(before, y, s=26, color=OURS, zorder=3,
           label="tracking the reference")
ax.scatter(after, y, s=26, facecolor="white", edgecolor=OURS, lw=1.2,
           zorder=3, label="after image-set correction")
ax.set_xscale("log")
ax.set_xlim(1e-16, 1e0)
ax.set_yticks(list(y), [wsx[0] for wsx in ws], fontsize=7.5)
ax.set_ylim(len(ws) - 0.5, -1.6)
ax.set_xlabel("periodic $|\\Delta E|$ vs tblite (Hartree)", fontsize=8)
ax.legend(frameon=False, fontsize=7, loc="upper center", ncols=1,
          borderaxespad=0.0, handletextpad=0.4)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(HERE / "fig_ws_defect.pdf")
plt.close(fig)

print("wrote 4 figures to", HERE)
