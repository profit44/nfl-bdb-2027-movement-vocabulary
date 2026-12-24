"""Three-part statistical analysis of the Movement Vocabulary.

Test 1  Reliability    : is each primitive a repeatable trait?  (attempt-to-attempt within drill, cross-drill split-half)
Test 2  Carry-over     : does the Combine primitive predict the SAME primitive in NFL snaps? (partial r | size, class)
Test 3  Incremental    : do primitives add predictive value above stopwatch+size and above draft slot for role outcomes?
                         strict cross-class: train 2023+2024 draft classes -> test 2025 class; plus repeated 5-fold CV.
All CIs are percentile bootstraps over players (B = 1000).  Multiple testing: Benjamini-Hochberg FDR within each test.
"""
import json
import warnings

import numpy as np
import polars as pl
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import WORK, OUT, SKILLS, POSITIONS, SEED, N_BOOT
from clean_data import load_tables, STOPWATCH_DRILLS

RNG = np.random.default_rng(SEED)


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    if len(pv) == 0:
        return q
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pv)
    out[o] = np.minimum(r, 1)
    q[ok] = out
    return q


def corr_ci(x, y, n_boot=N_BOOT, rng=None):
    rng = rng or np.random.default_rng(SEED)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 10:
        return dict(r=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n)
    r, p = stats.pearsonr(x, y)
    idx = rng.integers(0, n, (n_boot, n))
    xb, yb = x[idx], y[idx]
    xb = xb - xb.mean(1, keepdims=True)
    yb = yb - yb.mean(1, keepdims=True)
    rb = (xb * yb).sum(1) / np.sqrt((xb ** 2).sum(1) * (yb ** 2).sum(1))
    lo, hi = np.nanpercentile(rb, [2.5, 97.5])
    return dict(r=float(r), lo=float(lo), hi=float(hi), p=float(p), n=int(n))


def residualize(v, Z):
    v = np.asarray(v, float)
    X = np.column_stack([np.ones(len(v)), Z])
    b, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ b


# ----------------------------------------------------------------------------------------------------- Test 1
def test1_reliability(reps, drill_player):
    rows = []
    for pos in POSITIONS:
        rp = reps.filter(pl.col("combine_position") == pos)
        dp = drill_player.filter(pl.col("combine_position") == pos)
        for s in SKILLS:
            z = f"z_{s}"
            # (a) attempt-to-attempt within the same drill: first two valid attempts, pooled across drills
            pr = (rp.filter(pl.col(z).is_not_null()).sort("attempt")
                  .group_by("nfl_id", "drill").agg(pl.col(z).head(2).alias("v")).filter(pl.col("v").list.len() == 2).sort("nfl_id", "drill"))
            a1 = np.array([v[0] for v in pr["v"]]); a2 = np.array([v[1] for v in pr["v"]])
            pid = pr["nfl_id"].to_numpy()
            within = _cluster_corr(a1, a2, pid)
            # (b) cross-drill split-half: each player's distinct drills randomly split into two halves
            d = dp.filter(pl.col(s).is_not_null()).select("nfl_id", "drill", s)
            g = d.group_by("nfl_id").agg(pl.col(s), pl.col("drill")).filter(pl.col(s).list.len() >= 2).sort("nfl_id")
            vals = [np.array(v) for v in g[s]]
            cross = _split_half(vals)
            rows.append(dict(position=pos, skill=s, within_r=within["r"], within_lo=within["lo"], within_hi=within["hi"],
                             within_pairs=within["n"], cross_r=cross["r"], cross_lo=cross["lo"], cross_hi=cross["hi"],
                             cross_sb=cross["sb"], cross_players=cross["n"]))
    return pl.DataFrame(rows)


def _cluster_corr(a1, a2, pid, n_boot=N_BOOT):
    n = len(a1)
    if n < 10:
        return dict(r=np.nan, lo=np.nan, hi=np.nan, n=n)
    r = float(np.corrcoef(a1, a2)[0, 1])
    u = np.unique(pid)
    groups = [np.where(pid == k)[0] for k in u]
    rng = np.random.default_rng(SEED)
    rb = []
    for _ in range(n_boot):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))])
        rb.append(np.corrcoef(a1[pick], a2[pick])[0, 1])
    lo, hi = np.nanpercentile(rb, [2.5, 97.5])
    return dict(r=r, lo=float(lo), hi=float(hi), n=n)


def _split_half(vals, n_split=20, n_boot=N_BOOT):
    n = len(vals)
    if n < 10:
        return dict(r=np.nan, lo=np.nan, hi=np.nan, sb=np.nan, n=n)
    rng = np.random.default_rng(SEED)

    def halves(ix, rr):
        h1, h2 = np.empty(len(ix)), np.empty(len(ix))
        for j, i in enumerate(ix):
            v = vals[i][rr.permutation(len(vals[i]))]
            k = len(v) // 2
            h1[j], h2[j] = v[:k].mean(), v[k:].mean()
        return h1, h2

    rs = [np.corrcoef(*halves(np.arange(n), rng))[0, 1] for _ in range(n_split)]
    r = float(np.mean(rs))
    rb = [np.corrcoef(*halves(rng.integers(0, n, n), rng))[0, 1] for _ in range(n_boot)]
    lo, hi = np.nanpercentile(rb, [2.5, 97.5])
    sb = lambda x: 2 * x / (1 + x)
    return dict(r=r, lo=float(lo), hi=float(hi), sb=float(sb(r)), n=n)


# ----------------------------------------------------------------------------------------------------- Test 2
def player_frame():
    players, combine, career, _ = load_tables()
    pf = combine.join(players.select("nfl_id", "display_name", "nfl_position", "draft_round", "draft_overall_pick"), on="nfl_id", how="left")
    pf = pf.join(career, on="nfl_id", how="left")
    pf = pf.with_columns(
        undrafted=pl.col("draft_overall_pick").is_null().cast(pl.Int8),
        pick=pl.col("draft_overall_pick").fill_null(300),
        seasons=(2026 - pl.col("draft_year")),
    ).with_columns(log_pick=pl.col("pick").log(), start_rate=pl.col("career_games_started") / (17.0 * pl.col("seasons")))
    return pf


def test2_carryover(cp, gp, pf):
    rows, pairs = [], []
    for pos in POSITIONS:
        for s in SKILLS:
            g = gp.filter((pl.col("combine_position") == pos) & (pl.col("skill") == s)).select("nfl_id", "shr", "n", "m0", "m1")
            d = (pf.filter(pl.col("combine_position") == pos).select("nfl_id", "display_name", "draft_year", "combine_height", "combine_weight")
                 .join(cp.select("nfl_id", s, f"n_{s}"), on="nfl_id").join(g, on="nfl_id")
                 .filter(pl.col(s).is_not_null() & pl.col("shr").is_not_null()).sort("nfl_id"))
            if d.height < 15:
                rows.append(dict(position=pos, skill=s, n=d.height, r=np.nan, lo=np.nan, hi=np.nan, p=np.nan, raw_r=np.nan, game_rel=np.nan))
                continue
            Z = np.column_stack([d["combine_height"].to_numpy(), d["combine_weight"].to_numpy(),
                                 (d["draft_year"] == 2024).to_numpy().astype(float), (d["draft_year"] == 2025).to_numpy().astype(float)])
            x = residualize(d[s].to_numpy(), Z)
            y = residualize(d["shr"].to_numpy(), Z)
            c = corr_ci(x, y)
            raw = stats.pearsonr(d[s].to_numpy(), d["shr"].to_numpy())[0]
            m0, m1 = d["m0"].to_numpy(), d["m1"].to_numpy()
            ok = np.isfinite(m0) & np.isfinite(m1)
            sh = np.corrcoef(m0[ok], m1[ok])[0, 1]
            rows.append(dict(position=pos, skill=s, n=c["n"], r=c["r"], lo=c["lo"], hi=c["hi"], p=c["p"], raw_r=float(raw),
                             game_rel=float(2 * sh / (1 + sh))))
            pairs.append(d.with_columns(position=pl.lit(pos), skill=pl.lit(s), x_res=pl.Series(x), y_res=pl.Series(y))
                         .select("nfl_id", "display_name", "position", "skill", s, "shr", "x_res", "y_res").rename({s: "combine_z", "shr": "game"}))
    t = pl.DataFrame(rows)
    t = t.with_columns(q=pl.Series(bh(t["p"].to_numpy())))
    return t, pl.concat(pairs)


def drill_transfer(drill_player, gp, pf, min_n=25):
    """Per drill x skill: cross-drill consistency (r with the player's mean in OTHER drills) vs game carry-over."""
    rows = []
    for pos in POSITIONS:
        dp = drill_player.filter(pl.col("combine_position") == pos)
        for s in SKILLS:
            g = gp.filter((pl.col("combine_position") == pos) & (pl.col("skill") == s)).select("nfl_id", "shr")
            d = dp.filter(pl.col(s).is_not_null()).select("nfl_id", "drill", s)
            tot = d.group_by("nfl_id").agg(sm=pl.col(s).sum(), k=pl.len())
            d = d.join(tot, on="nfl_id").with_columns(other=(pl.col("sm") - pl.col(s)) / (pl.col("k") - 1))
            for dr in d["drill"].unique().sort().to_list():
                x = d.filter((pl.col("drill") == dr) & (pl.col("k") >= 2)).sort("nfl_id")
                cons = corr_ci(x[s].to_numpy(), x["other"].to_numpy(), n_boot=300) if x.height >= min_n else None
                y = d.filter(pl.col("drill") == dr).join(g, on="nfl_id").sort("nfl_id")
                tr = corr_ci(y[s].to_numpy(), y["shr"].to_numpy(), n_boot=300) if y.height >= min_n else None
                if cons and tr:
                    rows.append(dict(position=pos, skill=s, drill=dr, cons_r=cons["r"], cons_n=cons["n"], transfer_r=tr["r"],
                                     transfer_lo=tr["lo"], transfer_hi=tr["hi"], transfer_p=tr["p"], transfer_n=tr["n"]))
    return pl.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------- Test 3
def outcomes(pf):
    pp = pl.read_parquet(WORK / "plays.parquet")
    pos = pl.col("combine_position")
    rec = (pp.filter(pos.is_in(["WR", "TE"]) & (pl.col("role") == "route"))
           .group_by("nfl_id").agg(sep=pl.col("separation_at_pass_forward").mean(), sep_n=pl.col("separation_at_pass_forward").count(),
                                   epa_route=(pl.col("expected_points_added").filter(pl.col("target") == True).sum() / pl.len()), routes=pl.len()))
    dl = (pp.filter((pos == "DL") & (pl.col("role") == "pass_rush"))
          .group_by("nfl_id").agg(pressure_rate=pl.col("time_to_pressure").is_not_null().mean(), rush_n=pl.len(),
                                  get_off=pl.col("player_get_off").mean()))
    ol = (pp.filter((pos == "OL") & (pl.col("role") == "pass_block"))
          .group_by("nfl_id").agg(pressure_allowed_rate=pl.col("pressure_allowed").cast(pl.Float64).mean(), block_n=pl.len()))
    o = pf.select("nfl_id").join(rec, on="nfl_id", how="left").join(dl, on="nfl_id", how="left").join(ol, on="nfl_id", how="left")
    return o


BASE_A = ["combine_height", "combine_weight", "arm_length", "hand_size", "ten_yd_split", "forty", "vertical", "broad_jump",
          "three_cone", "short_shuttle", "bench_reps"]
BASE_B = BASE_A + ["log_pick", "undrafted"]

OUTCOMES = [
    # key, label, positions, column, min-volume column, min volume, sign (+1 = higher is better)
    ("rec_sep", "WR/TE separation at throw", ["WR", "TE"], "sep", "sep_n", 50, 1),
    ("rec_epa", "WR/TE EPA per route", ["WR", "TE"], "epa_route", "routes", 50, 1),
    ("dl_press", "DL pressure rate", ["DL"], "pressure_rate", "rush_n", 50, 1),
    ("ol_press", "OL pressure-allowed rate (lower=better)", ["OL"], "pressure_allowed_rate", "block_n", 50, -1),
    ("db_start", "DB start rate", ["DB"], "start_rate", None, 0, 1),
    ("all_start", "All positions start rate", list(POSITIONS), "start_rate", None, 0, 1),
]


def design(d, cols, train_mask):
    X = d.select(cols).to_numpy().astype(float)
    med = np.nanmedian(X[train_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    miss = ~np.isfinite(X)
    X = np.where(miss, med, X)
    extra = [miss[:, j].astype(float) for j, c in enumerate(cols) if miss[train_mask, j].mean() > 0.2]
    return np.column_stack([X] + extra) if extra else X


def _fit_pred(Xtr, ytr, Xte):
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ytr)
    return m.predict(Xte)


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def boot_delta(y, pa, pb, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.integers(0, n, (n_boot, n))
    out = []
    for i in idx:
        yy = y[i]
        if np.var(yy) == 0:
            continue
        out.append(r2(yy, pb[i]) - r2(yy, pa[i]))
    return np.percentile(out, [2.5, 97.5]), float(np.mean(np.array(out) > 0))


def test3_incremental(pf, cp, oc, n_rep=20):
    d0 = pf.join(cp.select(["nfl_id"] + SKILLS), on="nfl_id", how="left").join(oc, on="nfl_id", how="left").sort("nfl_id")
    rows, preds = [], {}
    for key, label, poss, col, vol, vmin, sign in OUTCOMES:
        d = d0.filter(pl.col("combine_position").is_in(poss) & pl.col(col).is_not_null())
        if vol:
            d = d.filter(pl.col(vol) >= vmin)
        y = d[col].to_numpy().astype(float) * sign
        posd = [(d["combine_position"] == p).to_numpy().astype(float) for p in poss[1:]]
        yr = d["draft_year"].to_numpy()
        sets = {"A": BASE_A, "B": BASE_B}
        for base in ("A", "B"):
            for test in ("cross_class", "cv"):
                if test == "cross_class":
                    tr = yr <= 2024
                    te = ~tr
                    Xa = design(d, sets[base], tr); Xc = design(d, sets[base] + SKILLS, tr)
                    if posd:
                        Xa = np.column_stack([Xa] + posd); Xc = np.column_stack([Xc] + posd)
                    pa = _fit_pred(Xa[tr], y[tr], Xa[te]); pc = _fit_pred(Xc[tr], y[tr], Xc[te])
                    yt = y[te]
                else:
                    pa_all, pc_all = np.zeros(len(y)), np.zeros(len(y))
                    for rep in range(n_rep):
                        kf = KFold(5, shuffle=True, random_state=SEED + rep)  # one row per player => grouped by player
                        for tri, tei in kf.split(y):
                            trm = np.zeros(len(y), bool); trm[tri] = True
                            Xa = design(d, sets[base], trm); Xc = design(d, sets[base] + SKILLS, trm)
                            if posd:
                                Xa = np.column_stack([Xa] + posd); Xc = np.column_stack([Xc] + posd)
                            pa_all[tei] += _fit_pred(Xa[tri], y[tri], Xa[tei]) / n_rep
                            pc_all[tei] += _fit_pred(Xc[tri], y[tri], Xc[tei]) / n_rep
                    pa, pc, yt = pa_all, pc_all, y
                    preds[(key, base)] = (d.select("nfl_id", "display_name", "combine_position", "draft_year", "draft_overall_pick",
                                                   "ngs_athleticism_score").with_columns(y=pl.Series(y), pred_base=pl.Series(pa), pred_mv=pl.Series(pc)))
                (lo, hi), pgt = boot_delta(yt, pa, pc)
                rows.append(dict(outcome=key, label=label, base=base, test=test, n_train=int(len(y) - len(yt)) if test == "cross_class" else int(len(y) * 0.8),
                                 n_test=int(len(yt)), r2_base=float(r2(yt, pa)), r2_mv=float(r2(yt, pc)), delta=float(r2(yt, pc) - r2(yt, pa)),
                                 lo=float(lo), hi=float(hi), p_boot_gt0=pgt,
                                 r_base=float(np.corrcoef(yt, pa)[0, 1]), r_mv=float(np.corrcoef(yt, pc)[0, 1])))
    return pl.DataFrame(rows), preds


def univariate_partials(pf, cp, oc):
    """Partial r of each Combine primitive with each role outcome given stopwatch+size+draft (all classes)."""
    d0 = pf.join(cp.select(["nfl_id"] + SKILLS), on="nfl_id", how="left").join(oc, on="nfl_id", how="left").sort("nfl_id")
    rows = []
    for key, label, poss, col, vol, vmin, sign in OUTCOMES:
        d = d0.filter(pl.col("combine_position").is_in(poss) & pl.col(col).is_not_null())
        if vol:
            d = d.filter(pl.col(vol) >= vmin)
        y = d[col].to_numpy().astype(float) * sign
        Z = design(d, BASE_B, np.ones(d.height, bool))
        posd = [(d["combine_position"] == p).to_numpy().astype(float) for p in poss[1:]]
        if posd:
            Z = np.column_stack([Z] + posd)
        for s in SKILLS:
            x = d[s].to_numpy().astype(float)
            ok = np.isfinite(x)
            if ok.sum() < 25:
                continue
            c = corr_ci(residualize(x[ok], Z[ok]), residualize(y[ok], Z[ok]))
            rows.append(dict(outcome=key, label=label, skill=s, **c))
    t = pl.DataFrame(rows)
    return t.with_columns(q=pl.Series(bh(t["p"].to_numpy())))


def scouting(preds, cp, carry):
    """Indy != Sunday: Sunday = role outcome z within position; Indy expectation = stopwatch+size+draft model (OOF);
    movement composite = mean Combine z over primitives with FDR-significant positive carry-over for that position."""
    keymap = {"WR": "rec_sep", "TE": "rec_sep", "DL": "dl_press", "OL": "ol_press", "DB": "db_start"}
    sig = carry.filter((pl.col("q") < 0.10) & (pl.col("r") > 0))
    out = []
    for pos, key in keymap.items():
        d = preds[(key, "B")].filter(pl.col("combine_position") == pos)
        sk = sig.filter(pl.col("position") == pos)["skill"].to_list() or SKILLS
        d = d.join(cp.select(["nfl_id"] + SKILLS), on="nfl_id", how="left")
        mv = d.select(sk).to_numpy().astype(float)
        comp = np.nanmean(np.where(np.isfinite(mv), mv, np.nan), axis=1) if mv.size else np.full(d.height, np.nan)
        y = d["y"].to_numpy(); res = y - d["pred_base"].to_numpy()
        sd = y.std()
        out.append(d.select("nfl_id", "display_name", "combine_position", "draft_year", "draft_overall_pick", "ngs_athleticism_score")
                   .with_columns(sunday_z=pl.Series((y - y.mean()) / sd), resid_z=pl.Series(res / sd), mv_comp=pl.Series(comp),
                                 mv_skills=pl.lit(",".join(sk)), outcome=pl.lit(key)))
    s = pl.concat(out)
    s = s.with_columns(indy_pct=pl.col("ngs_athleticism_score").rank().over("combine_position") / pl.len().over("combine_position") * 100)
    return s


def main():
    reps = pl.read_parquet(WORK / "combine_reps.parquet").sort("event_id")
    dpl = pl.read_parquet(WORK / "combine_drill_player.parquet").sort("nfl_id", "drill")
    cp = pl.read_parquet(WORK / "combine_player.parquet")
    cpn = pl.read_parquet(WORK / "combine_player_notrunc.parquet")
    gp = pl.read_parquet(WORK / "game_player.parquet")
    pf = player_frame()
    t1 = test1_reliability(reps, dpl)
    # sensitivity: exclude truncated 2024 BP45 reps and 2025 (off-grid) class
    t1_nt = test1_reliability(reps.filter(~pl.col("truncated_bp45")), dpl)
    t2, pairs = test2_carryover(cp, gp, pf)
    t2_nt, _ = test2_carryover(cpn, gp, pf)
    # sensitivity: Combine primitives from skill drills only (no stopwatch drills)
    reps_sd = reps.filter(~pl.col("drill").is_in(list(STOPWATCH_DRILLS)))
    from extract_skills import combine_player
    cp_sd = combine_player(reps_sd)
    t2_sd, _ = test2_carryover(cp_sd, gp, pf)
    t2_mean, _ = test2_carryover(cp, gp.with_columns(shr=pl.col("m")), pf)
    dt = drill_transfer(dpl, gp, pf)
    oc = outcomes(pf)
    t3, preds = test3_incremental(pf, cp, oc)
    up = univariate_partials(pf, cp, oc)
    sc = scouting(preds, cp, t2)
    for name, df in [("t1_reliability", t1), ("t1_reliability_notrunc", t1_nt), ("t2_carryover", t2), ("t2_carryover_notrunc", t2_nt),
                     ("t2_carryover_skilldrills_only", t2_sd), ("t2_carryover_gamemean", t2_mean), ("t2_pairs", pairs), ("drill_transfer", dt), ("t3_incremental", t3),
                     ("t3_partials", up), ("scouting", sc), ("outcomes", oc)]:
        df.write_csv(OUT / f"{name}.csv")
    for (k, b), df in preds.items():
        df.write_csv(OUT / f"preds_{k}_{b}.csv")
    return dict(t1=t1, t1_nt=t1_nt, t2=t2, t2_nt=t2_nt, t2_sd=t2_sd, dt=dt, t3=t3, up=up, sc=sc)


if __name__ == "__main__":
    import time
    t = time.time()
    R = main()
    pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_cols(20); pl.Config.set_float_precision(3)
    print(R["t2"].select("position","skill","n","r","lo","hi","q","raw_r","game_rel"))
    print("elapsed", round(time.time() - t, 1))
