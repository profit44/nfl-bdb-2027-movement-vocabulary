"""1600x900 cover image for the Kaggle Writeup card."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from config import OUT, ROOT, SKILLS, SKILL_LABEL, POSITIONS

t2 = pl.read_csv(OUT / "t2_carryover.csv")
M = np.full((6, 5), np.nan); Q = np.full((6, 5), np.nan)
for r in t2.iter_rows(named=True):
    if r["r"] is not None and np.isfinite(r["r"]):
        M[SKILLS.index(r["skill"]), POSITIONS.index(r["position"])] = r["r"]; Q[SKILLS.index(r["skill"]), POSITIONS.index(r["position"])] = r["q"]
BG = "#0b1f33"
fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
fig.text(0.05, 0.84, "MOVEMENT VOCABULARY", color="white", fontsize=48, fontweight="bold", family="DejaVu Sans")
fig.text(0.05, 0.755, "Does the NFL Combine measure repeatable", color="#cfd8e3", fontsize=23)
fig.text(0.05, 0.705, "movement skills, or drill-specific tricks?", color="#cfd8e3", fontsize=23)
lines = [("6", "movement primitives, one code path\nfor Combine drills and NFL snaps"),
         ("6,310", "Combine reps  |  205,356 NFL snaps\n510 prospects, 2023-25 classes"),
         ("2 / 29", "carry over to games:\nDL Launch Burst, WR Top-End Speed"),
         ("0", "outcomes improved beyond stopwatch\n+ draft slot (2023-24 -> 2025 test)")]
for i, (big, small) in enumerate(lines):
    y = 0.56 - i * 0.105
    fig.text(0.05, y, big, color="#e3a21a", fontsize=30, fontweight="bold", va="center")
    fig.text(0.205, y, small, color="white", fontsize=14, va="center", linespacing=1.3)
fig.text(0.05, 0.06, "NFL Big Data Bowl 2027  -  Combine tracking 2023-25 x Next Gen Stats 2023-25", color="#8fa3b8", fontsize=14)
ax = fig.add_axes([0.71, 0.17, 0.26, 0.60]); ax.set_facecolor(BG)
cmap = LinearSegmentedColormap.from_list("d", ["#2b6cb0", "#1a2f45", "#c8102e"])
norm = TwoSlopeNorm(0, -0.4, 0.4)
for i in range(6):
    for j in range(5):
        v = M[i, j]
        if np.isfinite(v):
            sig = Q[i, j] < 0.05
            ax.scatter(j, i, s=180 + 2400 * abs(v), color=cmap(norm(v)), edgecolor="#e3a21a" if sig else "#33506d", lw=3 if sig else 1, zorder=3)
            if sig:
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color="white", fontsize=12, fontweight="bold", zorder=4)
        else:
            ax.scatter(j, i, s=60, color="#33506d", zorder=2)
ax.set_xlim(-0.6, 4.6); ax.set_ylim(5.6, -0.6)
ax.set_xticks(range(5)); ax.set_xticklabels(POSITIONS, color="white", fontsize=14, fontweight="bold")
ax.set_yticks(range(6)); ax.set_yticklabels([SKILL_LABEL[s] for s in SKILLS], color="white", fontsize=12)
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.xaxis.tick_top()
fig.text(0.585, 0.115, "Combine -> NFL carry-over (partial r); gold ring = FDR q < 0.05", color="#8fa3b8", fontsize=12)
out = ROOT / "docs" / "cover.png"; out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=100, facecolor=BG)
print(out)
