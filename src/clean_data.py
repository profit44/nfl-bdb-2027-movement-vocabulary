"""Clean data layer.

Every verified data trap is handled explicitly here:
  1. combine_tracking.dis is NOT consistent with x/y displacement (sum ratio ~0.61); it is dropped and all
     kinematics are recomputed from x, y at 10 Hz so Combine and game units are identical (yards, yd/s, yd/s^2).
  2. 'a' is an unsigned magnitude in both sources; we derive signed tangential acceleration dv/dt and signed
     lateral (centripetal) acceleration (v x a)/|v| from smoothed trajectories, masking heading when v < 0.5 yd/s.
  3. 2024 BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION reps are truncated (~6 s vs ~10-12 s in 2023/2025): flagged.
  4. 2025 Combine coordinates are off the 1/60-yd grid used in 2023-24 (different processing): flagged; all Combine
     metrics are z-scored within drill x year, which absorbs level shifts.
  5. Drill-name spelling variants are normalised; left/right labelled from the name or the opening movement.
  6. BALL rows are excluded from player kinematics.
"""
import numpy as np
import polars as pl

from config import DATA_DIR, WORK, DT, MIN_SPEED_DIR, SEASONS

DRILL_ALIASES = {
    "PASS_PRO-MIRROR_DRILL": "PASS_PRO_MIRROR_DRILL",
    "LINE": "LINE_DRILL",
    "OVER_THE_SHOULDER_ADJUST": "OVER_SHOULDER_ADJUST",
    "SPEED_OUT_LEFT": "SPEED_OUT_ROUTE_LEFT",
}
# drills whose purpose is lateral / mirror movement (used for the Lateral Quickness primitive)
LATERAL_DRILLS = {
    "SHORT_SHUTTLE", "PASS_PRO_MIRROR_DRILL", "FIVE_YARD_WAVE_DRILL_SLIDE_AND_SHUFFLE",
    "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION", "FOUR_BAG_AGILITY_DRILL", "BOX_DRILL", "W_DRILL",
    "THREE_CONE_DRILL",
}
STOPWATCH_DRILLS = {"FORTY_YARD_DASH", "SHORT_SHUTTLE", "THREE_CONE_DRILL"}


def read_csv(name, **kw):
    return pl.read_csv(DATA_DIR / name, null_values=["NA", ""], infer_schema_length=100000, **kw)


def load_tables():
    players = read_csv("players.csv")
    combine = read_csv("combine_results.csv")
    career = read_csv("player_career_successes.csv")
    games = read_csv("games.csv")
    return players, combine, career, games


def kinematics(lf: pl.LazyFrame, key) -> pl.LazyFrame:
    """Smoothed 10 Hz kinematics from x, y only (yards). lf must be sorted by key then time, with column 'f'."""
    o = lambda e: e.over(key)
    lf = lf.with_columns(
        xs=o(pl.col("x").rolling_mean(5, center=True, min_samples=3)),
        ys=o(pl.col("y").rolling_mean(5, center=True, min_samples=3)),
    )
    lf = lf.with_columns(
        vx=o((pl.col("xs").shift(-1) - pl.col("xs").shift(1)) / (2 * DT)),
        vy=o((pl.col("ys").shift(-1) - pl.col("ys").shift(1)) / (2 * DT)),
    )
    lf = lf.with_columns(
        vx=o(pl.col("vx").rolling_mean(3, center=True, min_samples=2)),
        vy=o(pl.col("vy").rolling_mean(3, center=True, min_samples=2)),
    )
    lf = lf.with_columns(v=(pl.col("vx") ** 2 + pl.col("vy") ** 2).sqrt())
    lf = lf.with_columns(
        ax=o((pl.col("vx").shift(-1) - pl.col("vx").shift(1)) / (2 * DT)),
        ay=o((pl.col("vy").shift(-1) - pl.col("vy").shift(1)) / (2 * DT)),
        at=o((pl.col("v").shift(-1) - pl.col("v").shift(1)) / (2 * DT)),  # signed tangential dv/dt
    )
    lf = lf.with_columns(
        # signed lateral / centripetal acceleration = (v x a)/|v| = v * dtheta/dt ; masked when heading is undefined
        an=pl.when(pl.col("v") >= MIN_SPEED_DIR)
        .then((pl.col("vx") * pl.col("ay") - pl.col("vy") * pl.col("ax")) / pl.col("v"))
        .otherwise(None),
        v05=o(pl.col("v").rolling_mean(5, center=True, min_samples=5)),  # 0.5 s sustained speed
        vy05=o(pl.col("vy").abs().rolling_mean(5, center=True, min_samples=5)),
    )
    return lf


def clean_combine():
    ct = read_csv("combine_tracking.csv")
    n_ball = ct.filter(pl.col("entity_type") == "BALL").height
    p = ct.filter(pl.col("entity_type") == "PLAYER").drop("entity_type")
    p = p.with_columns(
        drill_raw=pl.col("drill_name"),
        drill=pl.col("drill_name").replace(DRILL_ALIASES),
        t=pl.col("time").str.to_datetime(),
    ).sort("event_id", "t")
    p = p.with_columns(f=pl.int_range(pl.len()).over("event_id"))
    p = p.with_columns(step=((pl.col("x").diff() ** 2 + pl.col("y").diff() ** 2).sqrt()).over("event_id"))
    audit = {
        "combine_rows": ct.height, "combine_ball_rows": n_ball, "combine_player_rows": p.height,
        "combine_events": p["event_id"].n_unique(),
        "dis_over_xy_by_year": p.group_by("draft_year").agg((pl.col("dis").sum() / pl.col("step").sum()).alias("r")).sort("draft_year").rows(),
        "s_dt_over_xy_by_year": p.group_by("draft_year").agg(((pl.col("s") * DT).sum() / pl.col("step").sum()).alias("r")).sort("draft_year").rows(),
        "grid160_frac_by_year": p.group_by("draft_year").agg(
            ((pl.col("x") * 60 - (pl.col("x") * 60).round()).abs() < 1e-6).mean().alias("frac")).sort("draft_year").rows(),
        "drill_alias_rows": p.filter(pl.col("drill_raw") != pl.col("drill")).group_by("drill_raw", "drill").len().rows(),
    }
    lf = kinematics(p.lazy(), "event_id")
    df = lf.collect().sort("event_id", "f")
    # event level flags
    ev = df.group_by("event_id").agg(
        pl.col("draft_year").first(), pl.col("nfl_id").first(), pl.col("drill").first(), pl.col("drill_type").first(),
        pl.col("drill_raw").first(), pl.col("attempt").first(), n=pl.len(),
        x0=pl.col("x").first(), y0=pl.col("y").first(),
        dy_open=(pl.col("y").gather(pl.min_horizontal(pl.len() - 1, 10)) - pl.col("y").first()).first(),
        dx_open=(pl.col("x").gather(pl.min_horizontal(pl.len() - 1, 10)) - pl.col("x").first()).first(),
    )
    med = ev.group_by("drill", "draft_year").agg(pl.col("n").median().alias("n_med_dy"))
    ev = ev.join(med, on=["drill", "draft_year"]).with_columns(
        truncated_bp45=(pl.col("drill") == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION") & (pl.col("draft_year") == 2024),
        grid2025=pl.col("draft_year") == 2025,
        side=pl.when(pl.col("drill").str.contains("LEFT")).then(pl.lit("L"))
        .when(pl.col("drill").str.contains("RIGHT")).then(pl.lit("R"))
        .when(pl.col("dy_open") > 0.5).then(pl.lit("L")).when(pl.col("dy_open") < -0.5).then(pl.lit("R"))
        .otherwise(pl.lit("C")),
    )
    audit["bp45_frames_median_by_year"] = ev.filter(pl.col("drill") == "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION").group_by("draft_year").agg(pl.col("n").median()).sort("draft_year").rows()
    audit["n_truncated_bp45"] = int(ev["truncated_bp45"].sum())
    # validation of derived kinematics against vendor columns
    ok = df.drop_nulls(["v", "s"])
    audit["corr_v_vs_s"] = float(np.corrcoef(ok["v"], ok["s"])[0, 1])
    ok2 = df.drop_nulls(["ax", "ay", "a"]).with_columns(am=(pl.col("ax") ** 2 + pl.col("ay") ** 2).sqrt())
    audit["corr_absa_vs_a"] = float(np.corrcoef(ok2["am"], ok2["a"])[0, 1])
    audit["combine_a_min"] = float(df["a"].min())
    df = df.drop(["xs", "ys", "time"])
    df.write_parquet(WORK / "combine_kin.parquet")
    ev.write_parquet(WORK / "combine_events.parquet")
    return audit


GAME_COLS = ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dis", "event"]


def game_to_parquet(season):
    out = WORK / f"game_raw_{season}.parquet"
    if not out.exists():
        pl.scan_csv(DATA_DIR / f"game_tracking_{season}.csv", null_values=["NA", ""],
                    schema_overrides={"event": pl.Utf8, "time": pl.Utf8}).select(GAME_COLS).sink_parquet(out)
    return out


def clean_game(season, plays: pl.DataFrame, n_chunks=4):
    """Kinematics for the analysed post-snap window of every relevant play (memory-safe: chunked by game_id)."""
    src = game_to_parquet(season)
    key = ["game_id", "play_id", "nfl_id"]
    gids = pl.scan_parquet(src).select(pl.col("game_id").unique()).collect()["game_id"].sort().to_list()
    chunks = np.array_split(np.array(gids), n_chunks)
    outs, stats = [], {"rows_raw": 0, "rows_window": 0, "a_min": 1e9}
    pk = plays.select(key + ["window_s"]).lazy()
    for ch in chunks:
        lf = (pl.scan_parquet(src).filter(pl.col("game_id").is_in(ch.tolist()))
              .with_columns(t=pl.col("time").str.to_datetime()).sort(key + ["t"]))
        raw = lf.collect()
        stats["rows_raw"] += raw.height
        stats["a_min"] = min(stats["a_min"], float(raw["a"].min()))
        lfk = raw.lazy().with_columns(f=pl.int_range(pl.len()).over(key))
        snap = lfk.filter(pl.col("event") == "ball_snap").group_by(key).agg(f_snap=pl.col("f").min())
        lfk = lfk.join(snap, on=key, how="inner").join(pk, on=key, how="inner").sort(key + ["f"])  # joins do not preserve order
        # keep 1.0 s pre-snap (smoothing burn-in) through the analysed window
        lfk = lfk.filter((pl.col("f") >= pl.col("f_snap") - 10) & (pl.col("f") <= pl.col("f_snap") + (pl.col("window_s") * 10).cast(pl.Int64) + 3))
        lfk = kinematics(lfk, key).with_columns(fr=pl.col("f") - pl.col("f_snap"))
        lfk = lfk.filter((pl.col("fr") >= 0) & (pl.col("fr") <= (pl.col("window_s") * 10).cast(pl.Int64)))
        d = lfk.sort(key + ["fr"]).select(key + ["fr", "x", "y", "s", "a", "v", "vx", "vy", "at", "an", "v05", "vy05", "event"]).collect()
        stats["rows_window"] += d.height
        outs.append(d)
        del raw
    g = pl.concat(outs)
    g.write_parquet(WORK / f"game_kin_{season}.parquet")
    return stats


def build_plays():
    """Role-specific analysed plays with football context (from player_play + games)."""
    pp = pl.read_csv(DATA_DIR / "player_play.csv", null_values=["NA"], infer_schema_length=100000)
    games = read_csv("games.csv")
    _, combine, _, _ = load_tables()
    pp = pp.join(games.select("game_id", "season", "season_type", "week"), on="game_id", how="left")
    pp = pp.join(combine.select("nfl_id", "combine_position"), on="nfl_id", how="left")
    pp = pp.filter(pl.col("play_nullified_by_penalty") != "Y")
    is_pass = pl.col("pass_result").is_in(["C", "I", "IN", "S", "R"])
    pos = pl.col("combine_position")
    role = (pl.when(pos.is_in(["WR", "TE"]) & pl.col("route_ran").is_not_null()).then(pl.lit("route"))
            .when((pos == "DB") & is_pass & pl.col("lined_up_position").is_in(["CB", "SLOT_CB", "HIGH_SAFETY", "OLB", "MLB"])).then(pl.lit("coverage"))
            .when((pos == "OL") & pl.col("pressure_allowed").is_not_null()).then(pl.lit("pass_block"))
            .when((pos == "DL") & pl.col("player_get_off").is_not_null()).then(pl.lit("pass_rush"))
            .otherwise(None))
    pp = pp.with_columns(role=role).filter(pl.col("role").is_not_null())
    pp = pp.with_columns(window_s=pl.when(pl.col("role").is_in(["route", "coverage"])).then(4.0).otherwise(3.0))
    return pp


def main():
    import json
    audit = clean_combine()
    plays = build_plays()
    plays.write_parquet(WORK / "plays.parquet")
    audit["analysed_plays_by_role"] = plays.group_by("role").len().sort("role").rows()
    for s in SEASONS:
        audit[f"game_{s}"] = clean_game(s, plays.filter(pl.col("season") == s))
    with open(WORK / "audit_clean.json", "w") as fh:
        json.dump(audit, fh, indent=1, default=str)
    return audit


if __name__ == "__main__":
    import time
    t = time.time()
    a = main()
    for k, v in a.items():
        print(k, v)
    print("elapsed", round(time.time() - t, 1))
