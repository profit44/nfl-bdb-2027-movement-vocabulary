"""Movement Vocabulary extraction: six football-grounded primitives measured identically in Combine drills and
in NFL game snaps (same smoothing, same units, same definitions).

  launch    Launch Burst        peak signed tangential acceleration dv/dt in the first 1.0 s after movement onset / snap
  top_speed Top-End Speed       peak 0.5-s sustained speed
  braking   Hard Braking        peak deceleration (-dv/dt) while moving >= 1 yd/s
  turn      Turn Sharpness      peak lateral (centripetal) acceleration |v x a|/|v| while moving >= 2 yd/s
  reaccel   Re-Acceleration     peak dv/dt within 1.0 s after a break (local speed minimum >= 1.5 yd/s below the prior 1-s peak)
  lateral   Lateral Quickness   peak 0.5-s sustained speed along the lateral axis (game: sideline-to-sideline |vy|;
                                Combine: dominant movement axis of lateral/mirror/shuttle drills)
"""
import numpy as np
import polars as pl

from config import WORK, SKILLS, SEASONS, SEED
from clean_data import LATERAL_DRILLS, load_tables

CAP = {"at": 15.0, "an": 15.0, "v": 13.0}


def _guard(lf):
    return lf.with_columns(
        at=pl.when(pl.col("at").abs() <= CAP["at"]).then(pl.col("at")),
        an=pl.when(pl.col("an").abs() <= CAP["an"]).then(pl.col("an")),
        v05=pl.when(pl.col("v05") <= CAP["v"]).then(pl.col("v05")),
    )


def _break_cols(lf, key, fcol):
    o = lambda e: e.over(key)
    lf = lf.with_columns(frames_left=o(pl.col(fcol).max()) - pl.col(fcol))
    lf = lf.with_columns(
        vmin7=o(pl.col("v").rolling_min(7, center=True, min_samples=4)),
        vpast=o(pl.col("v").rolling_max(10, min_samples=1)),
        atfwd=o(pl.col("at").reverse().rolling_max(11, min_samples=1).reverse()),
    )
    return lf.with_columns(is_break=(pl.col("v") <= pl.col("vmin7")) & (pl.col("vpast") - pl.col("v") >= 1.5)
                          & (pl.col("frames_left") >= 8))  # need >= 0.8 s after the break to measure re-acceleration


def _aggs(fr_col, lateral_expr):
    return [
        pl.col("at").filter((pl.col(fr_col) >= 0) & (pl.col(fr_col) <= 10)).max().alias("launch"),
        pl.col("v05").max().alias("top_speed"),
        (-pl.col("at")).filter(pl.col("v") >= 1.0).max().alias("braking"),
        pl.col("an").abs().filter(pl.col("v") >= 2.0).max().alias("turn"),
        pl.col("atfwd").filter(pl.col("is_break")).max().alias("reaccel"),
        lateral_expr.alias("lateral"),
        pl.len().alias("frames"),
    ]


def combine_reps():
    k = pl.read_parquet(WORK / "combine_kin.parquet")
    ev = pl.read_parquet(WORK / "combine_events.parquet")
    key = "event_id"
    onset = k.filter(pl.col("v") >= 0.5).group_by(key).agg(f_on=pl.col("f").min())
    lf = k.lazy().join(onset.lazy(), on=key, how="left").sort(key, "f").with_columns(fo=pl.col("f") - pl.col("f_on"))
    lf = _guard(lf)
    lf = _break_cols(lf, key, "f")
    # principal (dominant) movement axis of the rep from velocity second moments
    ax = k.group_by(key).agg(ang=0.5 * pl.arctan2(2 * (pl.col("vx") * pl.col("vy")).sum(),
                                                  (pl.col("vx") ** 2).sum() - (pl.col("vy") ** 2).sum()))
    lf = lf.join(ax.lazy(), on=key).sort(key, "f").with_columns(
        vax=(pl.col("vx") * pl.col("ang").cos() + pl.col("vy") * pl.col("ang").sin()).abs())
    lf = lf.with_columns(vax05=pl.col("vax").rolling_mean(5, center=True, min_samples=5).over(key))
    reps = lf.group_by(key).agg(_aggs("fo", pl.col("vax05").max())).collect()
    reps = reps.join(ev, on=key)
    # drill-specific validity: a straight-line 40 has no cuts; post-finish slow-down is not a football break
    straight = pl.col("drill") == "FORTY_YARD_DASH"
    reps = reps.with_columns(
        braking=pl.when(straight).then(None).otherwise(pl.col("braking")),
        turn=pl.when(straight).then(None).otherwise(pl.col("turn")),
        reaccel=pl.when(straight).then(None).otherwise(pl.col("reaccel")),
        lateral=pl.when(pl.col("drill").is_in(list(LATERAL_DRILLS))).then(pl.col("lateral")).otherwise(None),
    )
    _, combine, _, _ = load_tables()
    reps = reps.join(combine.select("nfl_id", "combine_position"), on="nfl_id", how="left")
    # z-score within drill x draft year (absorbs drill difficulty and the 2025 coordinate-processing change)
    for s in SKILLS:
        g = pl.col(s)
        n = g.count().over(["drill", "draft_year"])
        reps = reps.with_columns(
            pl.when(n >= 8).then((g - g.mean().over(["drill", "draft_year"])) / g.std().over(["drill", "draft_year"]))
            .otherwise(None).alias(f"z_{s}"))
    return reps


def combine_player(reps, exclude_truncated=False):
    r = reps.filter(~pl.col("truncated_bp45")) if exclude_truncated else reps
    agg = []
    for s in SKILLS:
        agg += [pl.col(f"z_{s}").mean().alias(s), pl.col(f"z_{s}").count().alias(f"n_{s}")]
    return r.group_by("nfl_id").agg(agg)


def combine_drill_player(reps):
    agg = [pl.col(f"z_{s}").mean().alias(s) for s in SKILLS] + [pl.len().alias("reps")]
    return reps.group_by("nfl_id", "combine_position", "drill").agg(agg)


def game_plays():
    plays = pl.read_parquet(WORK / "plays.parquet")
    key = ["game_id", "play_id", "nfl_id"]
    outs = []
    for s in SEASONS:
        lf = _guard(pl.scan_parquet(WORK / f"game_kin_{s}.parquet").sort(key + ["fr"]))
        lf = _break_cols(lf, key, "fr")
        outs.append(lf.group_by(key).agg(_aggs("fr", pl.col("vy05").max())).collect())
    g = pl.concat(outs)
    g = g.join(plays, on=key, how="inner").sort(key)
    # launch is undefined for players already moving at the snap
    g = g.with_columns(launch=pl.when(pl.col("in_motion_at_ball_snap") == True).then(None).otherwise(pl.col("launch")))
    return g


CONTEXT = {
    "WR": ["season", "lined_up_position", "route_ran", "offense_formation", "team_coverage_man_zone", "down"],
    "TE": ["season", "lined_up_position", "route_ran", "offense_formation", "team_coverage_man_zone", "down"],
    "DB": ["season", "lined_up_position", "team_coverage_type", "coverage_assignment", "offense_formation", "down"],
    "OL": ["season", "lined_up_position", "offense_formation", "pass_rushers_encountered", "down"],
    "DL": ["season", "lined_up_position", "offense_formation", "blitzing", "down"],
}


def _onehot(df, cols):
    mats = []
    for c in cols:
        v = df[c].cast(pl.Utf8).fill_null("NA").to_numpy()
        lv, inv = np.unique(v, return_inverse=True)
        m = np.zeros((len(v), len(lv) - 1))
        idx = inv - 1
        ok = idx >= 0
        m[np.arange(len(v))[ok], idx[ok]] = 1.0
        mats.append(m)
    return np.hstack(mats) if mats else np.zeros((df.height, 0))


def context_adjust(g):
    """Remove football-context effects (alignment, route, coverage, formation, down, season) per position via OLS;
    adjusted value = residual + position mean (keeps natural units)."""
    out = []
    for pos, cols in CONTEXT.items():
        d = g.filter(pl.col("combine_position") == pos)
        X = _onehot(d, cols)
        X = np.hstack([np.ones((d.height, 1)), X])
        adj = {}
        for s in SKILLS:
            y = d[s].to_numpy().astype(float)
            ok = np.isfinite(y)
            beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
            res = np.full_like(y, np.nan)
            res[ok] = y[ok] - X[ok] @ beta + y[ok].mean()
            adj[f"adj_{s}"] = res
        out.append(d.with_columns([pl.Series(k, v).fill_nan(None) for k, v in adj.items()]))
    return pl.concat(out)


def game_player(ga, min_plays=20, q=0.90, n_boot=100):
    """Player-level game primitive = near-max game effort: 90th percentile of context-adjusted per-snap peaks
    (Combine drills are max-effort, so we compare against a player's near-max game efforts), empirical-Bayes shrunk
    toward the position mean using a bootstrap SE.  The plain mean is kept as a sensitivity measure ('m')."""
    rng = np.random.default_rng(SEED)
    rows = []
    for s in SKILLS:
        a = f"adj_{s}"
        d = ga.filter(pl.col(a).is_not_null()).select("nfl_id", "combine_position", a)
        grp = d.group_by("nfl_id", "combine_position").agg(pl.col(a)).filter(pl.col(a).list.len() >= min_plays).sort("nfl_id")
        recs = []
        for pid, pos, vals in grp.iter_rows():
            v = np.asarray(vals, float)
            n = len(v)
            p90 = np.quantile(v, q)
            bs = np.quantile(v[rng.integers(0, n, (n_boot, n))], q, axis=1)
            h = rng.permutation(n)
            recs.append((pid, pos, p90, float(np.var(bs, ddof=1)), n, float(v.mean()),
                         float(np.quantile(v[h[: n // 2]], q)), float(np.quantile(v[h[n // 2:]], q))))
        st = pl.DataFrame(recs, schema=["nfl_id", "combine_position", "cap", "se2", "n", "m", "m0", "m1"], orient="row")
        parts = []
        for pos in sorted(st["combine_position"].unique().to_list()):
            dd = st.filter(pl.col("combine_position") == pos)
            mu = dd["cap"].mean()
            se2 = dd["se2"].to_numpy()
            tau2 = max(float(np.var(dd["cap"].to_numpy(), ddof=1) - np.mean(se2)), 1e-9)
            w = tau2 / (tau2 + se2)
            parts.append(dd.with_columns(shr=pl.Series(mu + w * (dd["cap"].to_numpy() - mu)), w=pl.Series(w)))
        rows.append(pl.concat(parts).with_columns(skill=pl.lit(s)))
    return pl.concat(rows)


def main():
    reps = combine_reps()
    reps.write_parquet(WORK / "combine_reps.parquet")
    combine_player(reps).write_parquet(WORK / "combine_player.parquet")
    combine_player(reps, exclude_truncated=True).write_parquet(WORK / "combine_player_notrunc.parquet")
    combine_drill_player(reps).write_parquet(WORK / "combine_drill_player.parquet")
    g = game_plays()
    ga = context_adjust(g)
    ga.write_parquet(WORK / "game_plays_skill.parquet")
    gp = game_player(ga)
    gp.write_parquet(WORK / "game_player.parquet")
    return reps, ga, gp


if __name__ == "__main__":
    import time
    t = time.time()
    reps, ga, gp = main()
    pl.Config.set_tbl_width_chars(200); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_rows(40)
    print("reps", reps.height, "players", reps["nfl_id"].n_unique())
    print(reps.select(["launch","top_speed","braking","turn","reaccel","lateral"]).describe())
    print("game plays", ga.height)
    print(ga.group_by("combine_position").agg([pl.col(s).median().alias(s) for s in SKILLS] + [pl.len()]).sort("combine_position"))
    print(gp.group_by("combine_position","skill").agg(pl.len(), pl.col("n").median().alias("med_n"), pl.col("w").mean().alias("w"), pl.corr("m0","m1").alias("split_r")).sort("combine_position","skill"))
    print("elapsed", round(time.time() - t, 1))
