"""Publication figures (300 DPI). 6 figures + 1 summary table."""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from config import WORK, OUT, FIG, SKILLS, SKILL_LABEL, POSITIONS, SEASONS

warnings.filterwarnings("ignore")
INK = "#1d2733"; MUTED = "#6b7785"; GRID = "#e6e9ee"; BG = "white"
NAVY = "#0b3c5d"; RED = "#c8102e"; GOLD = "#e3a21a"; TEAL = "#1b998b"; GREY = "#b8c0c8"
POS_COL = {"WR": "#c8102e", "TE": "#e3a21a", "DB": "#1b998b", "OL": "#0b3c5d", "DL": "#7b2cbf"}
DIV = LinearSegmentedColormap.from_list("div", ["#2b6cb0", "#f4f6f8", "#c8102e"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f6f8", "#9ecae1", "#0b3c5d"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11.5, "figure.dpi": 100, "savefig.dpi": 300, "axes.titlelocation": "left",
})
OUTCOME_LABEL = {"rec_sep": "WR/TE separation", "rec_epa": "WR/TE EPA / route", "dl_press": "DL pressure rate",
                 "ol_press": "OL pressure allowed (inv.)", "db_start": "DB start rate", "all_start": "Start rate (all)"}


def L(name):
    return pl.read_csv(OUT / f"{name}.csv")


def title(fig, t, sub):
    fig.text(0.012, 0.985, t, fontsize=15, fontweight="bold", va="top", color=INK)
    fig.text(0.012, 0.935, sub, fontsize=10, va="top", color=MUTED)


def save(fig, name):
    fig.savefig(FIG / name, dpi=300, facecolor=BG)
    plt.close(fig)
    return FIG / name


def stars(q):
    return "**" if q < 0.05 else ("*" if q < 0.10 else "")


# ------------------------------------------------------------------------------------------------ Figure 1
def fig1():
    t1, t2, up = L("t1_reliability"), L("t2_carryover"), L("t3_partials")
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), gridspec_kw=dict(width_ratios=[5, 5, 5], wspace=0.32))
    fig.subplots_adjust(left=0.1, right=0.985, top=0.78, bottom=0.1)
    title(fig, "Movement Transfer Map: repeatable at Indy is not the same as visible on Sunday",
          "Six movement primitives measured identically in Combine drills (2023-25) and NFL snaps (2023-25 seasons). Cells: point estimate; "
          "brackets: 95% bootstrap CI.\n** FDR q<0.05, * q<0.10 (Benjamini-Hochberg within panel). Grey = too few players (<15).")
    ylabels = [SKILL_LABEL[s] for s in SKILLS]
    # panel A reliability (cross-drill split-half, Spearman-Brown)
    A = np.full((6, 5), np.nan); Alo = A.copy(); Ahi = A.copy()
    for r in t1.iter_rows(named=True):
        i, j = SKILLS.index(r["skill"]), POSITIONS.index(r["position"])
        if r["cross_players"] >= 15:
            sb = lambda x: 2 * x / (1 + x)
            A[i, j], Alo[i, j], Ahi[i, j] = sb(r["cross_r"]), sb(r["cross_lo"]), sb(r["cross_hi"])
    B = np.full((6, 5), np.nan); Blo = B.copy(); Bhi = B.copy(); Bq = B.copy()
    for r in t2.iter_rows(named=True):
        i, j = SKILLS.index(r["skill"]), POSITIONS.index(r["position"])
        if r["n"] >= 15 and r["r"] is not None and np.isfinite(r["r"]):
            B[i, j], Blo[i, j], Bhi[i, j], Bq[i, j] = r["r"], r["lo"], r["hi"], r["q"]
    outs = ["rec_sep", "dl_press", "ol_press", "db_start", "all_start"]
    C = np.full((6, 5), np.nan); Clo = C.copy(); Chi = C.copy(); Cq = C.copy()
    for r in up.iter_rows(named=True):
        if r["outcome"] in outs:
            i, j = SKILLS.index(r["skill"]), outs.index(r["outcome"])
            C[i, j], Clo[i, j], Chi[i, j], Cq[i, j] = r["r"], r["lo"], r["hi"], r["q"]
    panels = [
        (axes[0], A, Alo, Ahi, None, SEQ, (0, 1), list(POSITIONS), "A  Reliability: cross-drill consistency",
         "Spearman-Brown split-half (different drills)"),
        (axes[1], B, Blo, Bhi, Bq, DIV, (-0.5, 0.5), list(POSITIONS), "B  Carry-over: Combine -> same skill in games",
         "partial r | height, weight, draft class"),
        (axes[2], C, Clo, Chi, Cq, DIV, (-0.5, 0.5), ["WR/TE\nseparation", "DL\npressure", "OL press.\nallowed (inv.)", "DB\nstart rate", "All\nstart rate"],
         "C  Value beyond stopwatch + draft slot", "partial r with role outcome | stopwatch, size, pick"),
    ]
    for ax, M, lo, hi, q, cmap, (vmin, vmax), xl, t, sub in panels:
        norm = TwoSlopeNorm(0, vmin, vmax) if vmin < 0 else plt.Normalize(vmin, vmax)
        Mm = np.ma.masked_invalid(M)
        ax.imshow(np.ones_like(M), cmap=LinearSegmentedColormap.from_list("g", ["#eceff2", "#eceff2"]), aspect="auto")
        ax.imshow(Mm, cmap=cmap, norm=norm, aspect="auto")
        for i in range(6):
            for j in range(5):
                if np.isfinite(M[i, j]):
                    dark = abs(norm(M[i, j]) - (0.5 if vmin < 0 else 0)) > (0.32 if vmin < 0 else 0.62)
                    col = "white" if dark else INK
                    s = stars(q[i, j]) if q is not None else ""
                    ax.text(j, i - 0.12, f"{M[i, j]:+.2f}{s}" if vmin < 0 else f"{M[i, j]:.2f}", ha="center", va="center",
                            fontsize=10.5, fontweight="bold", color=col)
                    ax.text(j, i + 0.22, f"[{lo[i, j]:+.2f}, {hi[i, j]:+.2f}]" if vmin < 0 else f"[{lo[i, j]:.2f}, {hi[i, j]:.2f}]",
                            ha="center", va="center", fontsize=7, color=col)
                else:
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=8.5, color=MUTED)
        ax.set_xticks(range(5)); ax.set_xticklabels(xl, fontsize=9)
        ax.set_yticks(range(6)); ax.set_yticklabels(ylabels if ax is axes[0] else [""] * 6, fontsize=10)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
        ax.set_title(t, fontsize=11.5, pad=22)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=MUTED)
        ax.xaxis.tick_top() if False else None
    return save(fig, "fig1_movement_transfer_map.png")


# ------------------------------------------------------------------------------------------------ Figure 2
def fig2():
    dt = L("drill_transfer")
    fig, ax = plt.subplots(figsize=(11.5, 8))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.13)
    title(fig, "Which drills measure a transferable skill, and which are drill-specific tricks?",
          f"Each dot = one Combine drill x movement primitive (n = {dt.height}; >= 25 players each). x: agreement with the same primitive in the player's OTHER drills.\n"
          "y: does it predict that primitive in NFL snaps (near-max game effort)? Dot size = players. Bars = 95% bootstrap CI on y for labelled points.")
    xs, ys = dt["cons_r"].to_numpy(), dt["transfer_r"].to_numpy()
    xc, yc = 0.3, 0.15
    ax.axvspan(xc, 1, ymin=0, ymax=1, color="#f7f9fb", zorder=0)
    ax.axvline(xc, color=GREY, lw=1, ls="--"); ax.axhline(yc, color=GREY, lw=1, ls="--"); ax.axhline(0, color=MUTED, lw=0.6)
    for pos in POSITIONS:
        d = dt.filter(pl.col("position") == pos)
        ax.scatter(d["cons_r"], d["transfer_r"], s=26 + 0.6 * d["transfer_n"].to_numpy(), color=POS_COL[pos], alpha=0.75,
                   edgecolor="white", linewidth=0.6, label=pos, zorder=3)
    xmin, xmax = min(-0.25, xs.min() - 0.05), max(0.95, xs.max() + 0.05)
    ymin, ymax = min(-0.45, ys.min() - 0.05), max(0.66, ys.max() + 0.12)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    q = dict(fontsize=11, fontweight="bold", alpha=0.9)
    n_tr = int(((xs > xc) & (ys > yc)).sum()); n_io = int(((xs > xc) & (ys <= yc)).sum())
    n_ds = int(((xs <= xc) & (ys > yc)).sum()); n_noise = int(((xs <= xc) & (ys <= yc)).sum())
    ax.text(xmax - 0.01, ymax - 0.02, f"TRANSFERABLE SKILL  (n = {n_tr})\nrepeatable and shows up on Sunday", ha="right", va="top", color=TEAL, **q)
    ax.text(xmax - 0.01, ymin + 0.02, f"INDY-ONLY TRAIT  (n = {n_io})\nrepeatable, but does not show up in games", ha="right", va="bottom", color=NAVY, **q)
    ax.text(xmin + 0.01, ymax - 0.02, f"DRILL-SPECIFIC SIGNAL  (n = {n_ds})\npredicts games, disagrees with other drills", ha="left", va="top", color=GOLD, **q)
    ymax = max(ymax, 0.62)
    ax.text(xmin + 0.01, ymin + 0.02, f"DRILL-SPECIFIC TRICK / NOISE  (n = {n_noise})", ha="left", va="bottom", color=RED, **q)
    # label the strongest transferable points and the strongest consistent-but-null points
    tr = dt.filter((pl.col("cons_r") > xc) & (pl.col("transfer_r") > yc)).sort("transfer_r", descending=True).head(4)
    io = dt.filter((pl.col("cons_r") > 0.5) & (pl.col("transfer_r").abs() < 0.1)).sort("cons_r", descending=True).head(2)
    spots_tr = [(0.60, 0.50), (0.62, 0.40), (0.05, 0.47), (0.05, 0.37)]
    spots_io = [(0.62, -0.20), (0.62, -0.30)]
    for lab, spots in ((tr, spots_tr), (io, spots_io)):
        for r, (tx, ty) in zip(lab.iter_rows(named=True), spots):
            x, y = r["cons_r"], r["transfer_r"]
            ax.errorbar(x, y, yerr=[[y - r["transfer_lo"]], [r["transfer_hi"] - y]], color=POS_COL[r["position"]], lw=1.1, alpha=0.55, zorder=2)
            txt = f"{r['position']} {SKILL_LABEL[r['skill']]} - {r['drill'].replace('_', ' ').title()[:28]}\nconsistency {x:.2f}, carry-over {y:+.2f} [{r['transfer_lo']:+.2f}, {r['transfer_hi']:+.2f}]"
            ax.annotate(txt, (x, y), xytext=(tx, ty), textcoords="data", ha="left", va="center", fontsize=7.8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7), zorder=5,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=POS_COL[r["position"]], lw=0.8, alpha=0.95))
    ax.set_xlabel("Cross-drill consistency  (r with same primitive in the player's other drills)")
    ax.set_ylabel("Game carry-over  (r with same primitive in NFL snaps)")
    ax.legend(title=None, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, -0.08), fontsize=9.5)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    return save(fig, "fig2_reliability_vs_transfer.png"), dict(n_points=dt.height, n_transferable=n_tr, n_indy_only=n_io,
                                       n_drill_signal=n_ds, n_trick_or_noise=n_noise,
                                       n_ci_above_0=int((dt["transfer_lo"] > 0).sum()))


# ------------------------------------------------------------------------------------------------ Figure 3
def _pick(pos, skill, pairs, drill_z, min_n=100):
    """Standout = best combined rank of the drill-specific Combine z (the drill shown) and the game near-max value."""
    gp = pl.read_parquet(WORK / "game_player.parquet").filter((pl.col("skill") == skill) & (pl.col("n") >= min_n)).select("nfl_id", "n", "m")
    d = pairs.filter((pl.col("position") == pos) & (pl.col("skill") == skill)).join(gp, on="nfl_id").join(drill_z, on="nfl_id")
    d = d.with_columns(score=pl.min_horizontal(pl.col("dz").rank(), pl.col("combine_z").rank(), pl.col("game").rank(), pl.col("m").rank())).sort("score", descending=True)
    return d.row(0, named=True)


def fig3():
    pairs = L("t2_pairs")
    kin = pl.read_parquet(WORK / "combine_kin.parquet")
    ev = pl.read_parquet(WORK / "combine_events.parquet")
    gps = pl.read_parquet(WORK / "game_plays_skill.parquet")
    gk = pl.concat([pl.read_parquet(WORK / f"game_kin_{s}.parquet").select("game_id", "play_id", "nfl_id", "fr", "v") for s in SEASONS])
    from clean_data import load_tables
    _, combine, _, _ = load_tables()
    specs = [("DL", "launch", "FORTY_YARD_DASH", 20, "pass-rush snaps", None),
             ("WR", "top_speed", "FORTY_YARD_DASH", 40, "GO routes", "GO")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.08, hspace=0.55, wspace=0.18)
    title(fig, "Same signature, Indy to Sunday: the two skills that carry over",
          "Speed-time profiles (10 Hz, smoothed x/y, yards). Left: Combine 40-yard dash reps from movement onset. Right: NFL snaps from the snap.\n"
          "Coloured = standout player (median of his reps / snaps); grey band = position interquartile range; dashed = position median.")
    picked = []
    for row, (pos, skill, drill, nfr, gl, route) in enumerate(specs):
        posids = combine.filter(pl.col("combine_position") == pos)["nfl_id"]
        e = ev.filter((pl.col("drill") == drill) & pl.col("nfl_id").is_in(posids))
        reps = pl.read_parquet(WORK / "combine_reps.parquet").filter(pl.col("event_id").is_in(e["event_id"]))
        dz = reps.group_by("nfl_id").agg(dz=pl.col(f"z_{skill}").mean()).drop_nulls()
        p = _pick(pos, skill, pairs, dz)
        p["dz"] = float(dz.filter(pl.col("nfl_id") == p["nfl_id"])["dz"][0])
        picked.append(p)
        pid = p["nfl_id"]; col = POS_COL[pos]
        k = kin.filter(pl.col("event_id").is_in(e["event_id"]))
        on = k.filter(pl.col("v") >= 0.5).group_by("event_id").agg(f0=pl.col("f").min())
        k = k.join(on, on="event_id").with_columns(fo=pl.col("f") - pl.col("f0")).filter((pl.col("fo") >= 0) & (pl.col("fo") <= nfr))
        def curves(df, idcol, tcol):
            M = df.pivot(index=idcol, on=tcol, values="v", aggregate_function="first").drop(idcol)
            cols = sorted(M.columns, key=lambda c: int(c))
            return M.select(cols).to_numpy().astype(float)
        allc = curves(k, "event_id", "fo")
        own = curves(k.filter(pl.col("nfl_id") == pid), "event_id", "fo")
        t = np.arange(allc.shape[1]) / 10
        ax = axes[row, 0]
        q1, med, q3 = np.nanpercentile(allc, [25, 50, 75], axis=0)
        ax.fill_between(t, q1, q3, color=GREY, alpha=0.45, lw=0, label=f"{pos} IQR")
        ax.plot(t, med, color=MUTED, ls="--", lw=1.4, label=f"{pos} median")
        ax.plot(t, np.nanmedian(own, axis=0), color=col, lw=2.8, label=p["display_name"])
        ax.set_title(f"{p['display_name']} ({pos})  -  Combine 40-yard dash  ({own.shape[0]} rep{'s' if own.shape[0] != 1 else ''})", fontsize=11)
        # Game curves
        sn = gps.filter((pl.col("combine_position") == pos))
        if route:
            sn = sn.filter(pl.col("route_ran") == route)
        g = gk.join(sn.select("game_id", "play_id", "nfl_id"), on=["game_id", "play_id", "nfl_id"]).filter(pl.col("fr") <= nfr)
        g = g.with_columns(key=pl.concat_str(["game_id", "play_id", "nfl_id"], separator="_"))
        gall = curves(g, "key", "fr"); gown = curves(g.filter(pl.col("nfl_id") == pid), "key", "fr")
        tg = np.arange(gall.shape[1]) / 10
        ax2 = axes[row, 1]
        q1, med, q3 = np.nanpercentile(gall, [25, 50, 75], axis=0)
        ax2.fill_between(tg, q1, q3, color=GREY, alpha=0.45, lw=0)
        ax2.plot(tg, med, color=MUTED, ls="--", lw=1.4)
        ax2.plot(tg, np.nanmedian(gown, axis=0), color=col, lw=2.8)
        ax2.set_title(f"{p['display_name']}  -  NFL {gl}  ({gown.shape[0]} snaps)", fontsize=11)
        lab = "Launch Burst" if skill == "launch" else "Top-End Speed"
        for a in (ax, ax2):
            a.set_xlabel("seconds"); a.set_ylabel("speed (yd/s)"); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        ax.text(0.01, 1.13, f"{'AB'[row]}  {lab}:  40-yd z = {p['dz']:+.2f}, all-drill z = {p['combine_z']:+.2f}  |  game near-max = {p['game']:.2f} "
                f"{'yd/s\u00b2' if skill == 'launch' else 'yd/s'}  ",
                transform=ax.transAxes, fontsize=10, color=INK, fontweight="bold")
    return save(fig, "fig3_drill_vs_game_overlay.png"), [dict(name=p["display_name"], position=p["position"], skill=p["skill"],
                                                             combine_z=p["combine_z"], game=p["game"]) for p in picked]


# ------------------------------------------------------------------------------------------------ Figure 4
def fig4():
    t3 = L("t3_incremental")
    fig, ax = plt.subplots(figsize=(12, 7.8))
    fig.subplots_adjust(left=0.22, right=0.75, top=0.83, bottom=0.1)
    title(fig, "Do movement primitives add value beyond the stopwatch and the draft board?",
          "Change in out-of-sample R\u00b2 when the six Combine primitives are added (ridge regression, alpha by internal CV). "
          "Diamonds: strict cross-class test\n(train 2023+2024 classes -> predict 2025 class). Circles: 20x repeated 5-fold CV, all classes. Bars: 95% bootstrap CI over players.")
    outs = ["rec_sep", "rec_epa", "dl_press", "ol_press", "db_start", "all_start"]
    yl, y = [], 0
    for o in outs:
        for base in ("A", "B"):
            for test, mk, off in (("cross_class", "D", -0.17), ("cv", "o", 0.17)):
                r = t3.filter((pl.col("outcome") == o) & (pl.col("base") == base) & (pl.col("test") == test)).row(0, named=True)
                sig = r["lo"] > 0
                c = TEAL if sig else (RED if r["hi"] < 0 else NAVY)
                X0, X1 = -0.3, 0.3
                lo, hi = max(r["lo"], X0), min(r["hi"], X1)
                ax.plot([lo, hi], [y + off] * 2, color=c, lw=2, alpha=0.85)
                if r["lo"] < X0:
                    ax.scatter(X0, y + off, marker="<", s=30, color=c)
                if r["hi"] > X1:
                    ax.scatter(X1, y + off, marker=">", s=30, color=c)
                ax.scatter(min(max(r["delta"], X0), X1), y + off, marker=mk, s=60, color=c, zorder=3, edgecolor="white")
                clip = f"  CI [{r['lo']:+.2f}, {r['hi']:+.2f}]" if (r["lo"] < X0 or r["hi"] > X1) else ""
                ax.text(1.02, y + off, f"{'2025 test' if test == 'cross_class' else '5-fold CV'}: {r['r2_base']:+.2f} -> {r['r2_mv']:+.2f}  (n={r['n_test']}){clip}",
                        fontsize=7.8, va="center", color=MUTED, transform=ax.get_yaxis_transform())
            yl.append(f"{OUTCOME_LABEL[o]}\nvs {'stopwatch + size' if base == 'A' else '+ draft slot'}")
            y += 1
        y += 0.35
    ys = []
    yy = 0
    for o in outs:
        for b in range(2):
            ys.append(yy); yy += 1
        yy += 0.35
    ax.set_yticks(ys); ax.set_yticklabels(yl, fontsize=9)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlim(-0.31, 0.31)
    ax.invert_yaxis()
    ax.set_xlabel("\u0394R\u00b2 (adding movement primitives)   <- hurts      helps ->")
    ax.text(1.02, -0.75, "out-of-sample R\u00b2: base -> +primitives", fontsize=8, color=MUTED, fontweight="bold", transform=ax.get_yaxis_transform())
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    h = [Line2D([], [], marker="D", ls="", color=NAVY, label="2023-24 -> 2025 cross-class"),
         Line2D([], [], marker="o", ls="", color=NAVY, label="repeated 5-fold CV"),
         Line2D([], [], color=TEAL, lw=2, label="CI above 0"), Line2D([], [], color=RED, lw=2, label="CI below 0"),
         Line2D([], [], color=NAVY, lw=2, label="CI spans 0")]
    ax.legend(handles=h, frameon=False, fontsize=8.5, loc="lower left", ncol=1)
    return save(fig, "fig4_incremental_value_forest.png")


# ------------------------------------------------------------------------------------------------ Figure 5
def fig5():
    sc = L("scouting")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.07, hspace=0.42, wspace=0.22)
    title(fig, "Indy \u2260 Sunday: who beat (and who missed) their stopwatch + draft-slot expectation",
          "x: NGS athleticism score percentile within position (the 'Indy' grade). y: role outcome residual vs a stopwatch + size + draft-slot model "
          "(out-of-fold, SD units).\nOutcomes: WR/TE separation at throw, DL pressure rate, OL pressure allowed (inverted), DB start rate. "
          "Ring = above-average Combine score on the position's transferable primitive(s).")
    lab_out = {"WR": "separation", "TE": "separation", "DL": "pressure rate", "OL": "pressure allowed (inv.)", "DB": "start rate"}
    picks = {}
    for ax, pos in zip(axes.flat, POSITIONS):
        d = sc.filter(pl.col("combine_position") == pos).drop_nulls(["indy_pct", "resid_z"])
        x, y = d["indy_pct"].to_numpy(), d["resid_z"].to_numpy()
        ax.axvline(50, color=GREY, ls="--", lw=1); ax.axhline(0, color=GREY, ls="--", lw=1)
        ax.scatter(x, y, s=22, color=POS_COL[pos], alpha=0.45, edgecolor="none")
        ring = d.filter(pl.col("mv_comp") > 0)
        ax.scatter(ring["indy_pct"], ring["resid_z"], s=44, facecolor="none", edgecolor=INK, lw=0.6, alpha=0.6)
        gems = d.filter(pl.col("indy_pct") < 60).sort("resid_z", descending=True).head(3)
        war = d.filter(pl.col("indy_pct") >= 75).sort("resid_z").head(2)
        picks[pos] = dict(gems=gems.select("display_name", "draft_year", "draft_overall_pick", "resid_z", "indy_pct", "mv_comp").to_dicts(),
                          warriors=war.select("display_name", "draft_year", "draft_overall_pick", "resid_z", "indy_pct", "mv_comp").to_dicts())
        ylim = max(3.4, np.nanmax(np.abs(y)) + 0.9)
        ax.set_ylim(-ylim, ylim); ax.set_xlim(-3, 103)
        items = [(r, TEAL, "left") for r in gems.iter_rows(named=True)] + [(r, RED, "right") for r in war.iter_rows(named=True)]
        gap = ylim * 0.13
        for grp in ("left", "right"):
            sel = sorted([it for it in items if it[2] == grp], key=lambda it: -it[0]["resid_z"])
            prev = None
            for r, col, ha in sel:
                ty = r["resid_z"]
                if prev is not None and ty > prev - gap:
                    ty = prev - gap
                prev = ty
                pk = f"#{int(r['draft_overall_pick'])}" if r["draft_overall_pick"] is not None else "UDFA"
                tx = r["indy_pct"] + (5 if ha == "left" else -5)
                ax.annotate(f"{r['display_name']} ({r['draft_year']}, {pk})", (r["indy_pct"], r["resid_z"]), xytext=(tx, ty), textcoords="data",
                            ha=ha, va="center", fontsize=7.6, color=col, fontweight="bold",
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.7),
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
                ax.scatter(r["indy_pct"], r["resid_z"], s=40, color=col, zorder=3, edgecolor="white")
        ax.set_title(f"{pos}  ({lab_out[pos]}, n={d.height})", color=POS_COL[pos])
        ax.text(2, ylim * 0.95, "HIDDEN GEMS", fontsize=8.5, color=TEAL, fontweight="bold", va="top")
        ax.text(101, -ylim * 0.95, "WORKOUT WARRIORS", fontsize=8.5, color=RED, fontweight="bold", ha="right", va="bottom")
        ax.set_xlabel("NGS athleticism percentile (within position)"); ax.set_ylabel("outcome vs expectation (SD)")
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax = axes.flat[5]; ax.axis("off")
    ax.text(0.0, 0.95, "How to read", fontsize=12, fontweight="bold", va="top")
    ax.text(0.0, 0.82, "Top-left: modest testers who out-produced\nwhat their 40, jumps, size and draft slot\npredicted (hidden gems).\n\n"
            "Bottom-right: elite testers who under-\nproduced that same expectation\n(workout warriors).\n\n"
            "Residuals are out-of-fold: a player's own\noutcome never trains his expectation.\n\n"
            "2025 class = rookie season only;\ntreat their residuals as provisional.", fontsize=9.6, va="top", color=INK, linespacing=1.35)
    return save(fig, "fig5_indy_vs_sunday_scouting.png"), picks


# ------------------------------------------------------------------------------------------------ Figure 6
def fig6():
    audit = json.load(open(WORK / "audit_clean.json"))
    kin = pl.read_parquet(WORK / "combine_kin.parquet")
    ev = pl.read_parquet(WORK / "combine_events.parquet")
    gps = pl.read_parquet(WORK / "game_plays_skill.parquet")
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.74, bottom=0.14, wspace=0.32)
    title(fig, "Data audit: four traps found, fixed and verified before any modelling",
          "All kinematics are rebuilt from x/y at 10 Hz so Combine and NFL units match exactly (yards, yd/s, yd/s\u00b2).")
    # A: dis vs xy displacement
    ax = axes[0]
    s = kin.filter(pl.col("step").is_not_null() & (pl.col("step") < 1.3)).sample(40000, seed=1)
    ax.hexbin(s["step"], s["dis"], gridsize=45, cmap=SEQ, mincnt=1, bins="log")
    ax.plot([0, 1.3], [0, 1.3], color=RED, lw=1.2, ls="--", label="y = x"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    rr = ", ".join(f"{y}: {r:.2f}" for y, r in audit["dis_over_xy_by_year"])
    ax.set_title("A  Combine 'dis' is not x/y distance", fontsize=11)
    ax.text(0.03, 0.97, f"non-linear vs x/y step;\nsum(dis)/sum(step)\n{rr}\n-> 'dis' dropped", transform=ax.transAxes, va="top", fontsize=8.2,
            bbox=dict(fc="white", ec=GREY, boxstyle="round,pad=0.3"))
    ax.set_xlabel("x/y step per frame (yd)"); ax.set_ylabel("provided dis per frame")
    # B: BP45 truncation
    ax = axes[1]
    e = ev.filter(pl.col("drill") == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION")
    for yr, c in zip(SEASONS, [NAVY, RED, TEAL]):
        v = e.filter(pl.col("draft_year") == yr)["n"].to_numpy() / 10
        ax.hist(v, bins=np.arange(3, 16, 0.4), color=c, alpha=0.7, label=f"{yr} (median {np.median(v):.1f} s, n={len(v)})")
    ax.set_title("B  2024 DB back-pedal reps truncated", fontsize=11)
    ax.set_xlabel("rep duration (s)"); ax.set_ylabel("reps"); ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0.03, 0.62, f"{audit['n_truncated_bp45']} reps flagged;\nall results re-run\nwithout them", transform=ax.transAxes, fontsize=8.2,
            bbox=dict(fc="white", ec=GREY, boxstyle="round,pad=0.3"))
    # C: grid / derived speed check
    ax = axes[2]
    s2 = kin.drop_nulls(["v", "s"]).sample(40000, seed=2)
    ax.hexbin(s2["s"], s2["v"], gridsize=45, cmap=SEQ, mincnt=1, bins="log")
    ax.plot([0, 12], [0, 12], color=RED, lw=1.2, ls="--")
    g = audit["grid160_frac_by_year"]
    ax.set_title("C  Derived speed matches vendor speed", fontsize=11)
    ax.text(0.03, 0.97, f"r = {audit['corr_v_vs_s']:.3f}\nx on 1/60-yd grid:\n2023 {g[0][1]:.1%}, 2024 {g[1][1]:.1%},\n2025 {g[2][1]:.2%} -> z within drill x year",
            transform=ax.transAxes, va="top", fontsize=8.2, bbox=dict(fc="white", ec=GREY, boxstyle="round,pad=0.3"))
    ax.set_xlabel("provided s (yd/s)"); ax.set_ylabel("derived |v| from x/y (yd/s)")
    # D: external validation of signed acceleration: game Launch Burst vs NGS get-off (DL)
    ax = axes[3]
    d = gps.filter(pl.col("combine_position") == "DL").drop_nulls(["launch", "player_get_off"]).group_by("nfl_id").agg(
        pl.col("launch").mean(), pl.col("player_get_off").mean(), pl.len()).filter(pl.col("len") >= 20)
    from scipy import stats
    r = stats.pearsonr(d["launch"], d["player_get_off"])
    ax.scatter(d["player_get_off"], d["launch"], s=22, color=POS_COL["DL"], alpha=0.7, edgecolor="white")
    b = np.polyfit(d["player_get_off"], d["launch"], 1); xx = np.linspace(d["player_get_off"].min(), d["player_get_off"].max(), 10)
    ax.plot(xx, np.polyval(b, xx), color=INK, lw=1.2)
    ax.set_title("D  Signed dv/dt vs NGS get-off", fontsize=11)
    ax.text(0.97, 0.97, f"DL players (>=20 rushes)\nr = {r[0]:.2f}, n = {d.height}", transform=ax.transAxes, ha="right", va="top", fontsize=8.2,
            bbox=dict(fc="white", ec=GREY, boxstyle="round,pad=0.3"))
    ax.set_xlabel("NGS player_get_off (s, lower = quicker)"); ax.set_ylabel("our game Launch Burst (yd/s\u00b2)")
    for a in axes:
        a.grid(color=GRID, lw=0.5); a.set_axisbelow(True)
    return save(fig, "fig6_data_audit_traps.png"), dict(getoff_r=float(r[0]), getoff_n=int(d.height), getoff_p=float(r[1]))


# ------------------------------------------------------------------------------------------------ Scout drill card
def drill_name(d):
    return d.replace("_", " ").title().replace("Ol ", "OL ")


def scout_card():
    """Coach-facing table: every drill x primitive whose game carry-over 95% CI is above 0, split by cross-drill agreement."""
    dt = L("drill_transfer")
    rows = []
    for pos in POSITIONS:
        d = dt.filter(pl.col("position") == pos)
        c = d.filter(pl.col("transfer_lo") > 0).sort("transfer_r", descending=True)
        for r in c.iter_rows(named=True):
            kind = "transferable skill (agrees with other drills)" if r["cons_r"] > 0.3 else "drill-specific signal (disagrees with other drills)"
            rows.append(dict(position=pos, primitive=SKILL_LABEL[r["skill"]], drill=drill_name(r["drill"]), type=kind,
                             consistency=round(r["cons_r"], 2), carry_over=round(r["transfer_r"], 2),
                             ci_lo=round(r["transfer_lo"], 2), ci_hi=round(r["transfer_hi"], 2), n=int(r["transfer_n"]),
                             drill_primitive_tested=d.height))
    card = pl.DataFrame(rows) if rows else pl.DataFrame()
    card.write_csv(OUT / "scout_drill_card.csv")
    lines = ["# Scout drill card: Combine drill x primitive combinations whose game carry-over 95% CI is above 0", "",
             "Generated by src/make_figures.py from results/drill_transfer.csv. Consistency = r with the same primitive in the player's other drills; "
             "carry-over = r with the same primitive in NFL snaps (raw, not size-adjusted). Drill-level results are exploratory: they are not FDR-corrected.", ""]
    for pos in POSITIONS:
        d = dt.filter(pl.col("position") == pos)
        sub = [r for r in rows if r["position"] == pos]
        lines.append(f"## {pos}: {len(sub)} of {d.height} drill x primitive combinations have a carry-over CI above 0")
        lines.append("")
        if not sub:
            best = d.sort("transfer_r", descending=True).row(0, named=True)
            lines.append(f"None. Strongest carry-over: {SKILL_LABEL[best['skill']]} in {drill_name(best['drill'])}, "
                         f"r = {best['transfer_r']:+.2f} [{best['transfer_lo']:+.2f}, {best['transfer_hi']:+.2f}], n = {best['transfer_n']}.")
            lines.append("")
            continue
        lines.append("| Primitive | Drill | Type | Consistency | Carry-over [95% CI] | n |")
        lines.append("|---|---|---|---|---|---|")
        for r in sub:
            t = "transferable skill" if r["consistency"] > 0.3 else "drill-specific signal"
            lines.append(f"| {r['primitive']} | {r['drill']} | {t} | {r['consistency']:.2f} | {r['carry_over']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {r['n']} |")
        lines.append("")
    (OUT / "scout_drill_card.md").write_text("\n".join(lines))
    return dict(n_ci_above_0=len(rows), by_pos={pos: sum(r["position"] == pos for r in rows) for pos in POSITIONS})


def main():
    res = {}
    fig1()
    _, res["fig2"] = fig2()
    _, res["fig3_players"] = fig3()
    fig4()
    _, res["fig5_picks"] = fig5()
    _, res["fig6"] = fig6()
    res["scout_card"] = scout_card()
    json.dump(res, open(OUT / "figure_facts.json", "w"), indent=1, default=str)
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps(r, indent=1, default=str)[:6000])
