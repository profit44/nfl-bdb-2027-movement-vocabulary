"""Consistency checks for Movement Vocabulary (NFL Big Data Bowl 2027).

Run from the repo root after the pipeline:  python -m pytest -q tests
Checks data invariants (shapes, ranges, no unexpected NaNs), figure/doc sync, and that every
headline number quoted in docs/KAGGLE_WRITEUP.md matches the computed result tables.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
WRITEUP = (ROOT / "docs" / "KAGGLE_WRITEUP.md").read_text()
POSITIONS = ["WR", "TE", "DB", "OL", "DL"]
SKILLS = ["launch", "top_speed", "braking", "turn", "reaccel", "lateral"]


def load(name):
    return pd.read_csv(RES / f"{name}.csv")


def f2(x):
    """Format like the writeup: two decimals, unicode minus."""
    return f"{x:+.2f}".replace("-", "\u2212")


def u2(x):
    return f"{x:.2f}".replace("-", "\u2212")


# ------------------------------------------------------------------ invariants
def test_result_tables_exist():
    for n in ["t1_reliability", "t2_carryover", "t3_incremental", "t3_partials", "drill_transfer", "scouting", "scout_drill_card"]:
        assert (RES / f"{n}.csv").exists(), n


def test_grid_shapes_and_keys():
    for n in ["t1_reliability", "t2_carryover", "t2_carryover_notrunc", "t2_carryover_gamemean", "t2_carryover_skilldrills_only"]:
        d = load(n)
        assert len(d) == 30, n
        assert set(d.position) == set(POSITIONS) and set(d.skill) == set(SKILLS), n
        assert not d.duplicated(["position", "skill"]).any(), n


def test_no_unexpected_nans():
    t2 = load("t2_carryover")
    bad = t2[t2[["r", "lo", "hi", "q"]].isna().any(axis=1)]
    # only OL Re-Acceleration is untestable (n = 13 < 15)
    assert set(zip(bad.position, bad.skill)) == {("OL", "reaccel")}
    assert (t2.n >= 0).all()
    t1 = load("t1_reliability")
    assert t1[["cross_r", "cross_sb"]].notna().all().all()
    dt = load("drill_transfer")
    assert dt.notna().all().all()
    t3 = load("t3_incremental")
    assert t3[["delta", "lo", "hi", "r2_base", "r2_mv"]].notna().all().all()


def test_ci_ordering_and_ranges():
    t2 = load("t2_carryover").dropna(subset=["r"])
    assert ((t2.lo <= t2.r) & (t2.r <= t2.hi)).all()
    assert t2.r.between(-1, 1).all() and t2.q.between(0, 1).all()
    assert (t2.q >= t2.p - 1e-12).all()
    t3 = load("t3_incremental")
    assert ((t3.lo <= t3.delta + 1e-9) & (t3.delta <= t3.hi + 1e-9)).all()
    assert np.allclose(t3.r2_mv - t3.r2_base, t3.delta, atol=1e-9)


def test_bh_fdr_recomputed():
    t2 = load("t2_carryover")
    p = t2.p.to_numpy(float)
    ok = np.isfinite(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    q = np.empty_like(pv)
    q[o] = np.minimum(r, 1)
    assert np.allclose(q, t2.q.to_numpy()[ok], atol=1e-9)


def test_drill_quadrants_partition():
    dt = load("drill_transfer")
    c, t = dt.cons_r > 0.3, dt.transfer_r > 0.15
    counts = [int((c & t).sum()), int((~c & t).sum()), int((c & ~t).sum()), int((~c & ~t).sum())]
    assert len(dt) == 235
    assert sum(counts) == 235
    assert counts == [27, 36, 36, 136]
    facts = json.load(open(RES / "figure_facts.json"))["fig2"]
    assert [facts["n_transferable"], facts["n_drill_signal"], facts["n_indy_only"], facts["n_trick_or_noise"]] == counts
    assert (dt.transfer_n >= 25).all()


def test_scout_card_matches_drill_table():
    dt = load("drill_transfer")
    card = load("scout_drill_card")
    assert len(card) == int((dt.transfer_lo > 0).sum()) == 26
    assert (card.ci_lo >= 0).all()  # rounded to 2 dp; source filter is transfer_lo > 0
    by = card.groupby("position").size().to_dict()
    assert by.get("OL", 0) == 0
    assert {k: by[k] for k in ["DL", "WR", "TE", "DB"]} == {"DL": 14, "WR": 7, "TE": 3, "DB": 2}
    top = dt.sort_values("transfer_r", ascending=False).iloc[0]
    assert (top.position, top.skill, top.drill) == ("WR", "top_speed", "FORTY_YARD_DASH")


def test_sensitivity_files_agree_on_hits():
    base = load("t2_carryover")
    hits = set(map(tuple, base[(base.q < 0.05) & (base.r > 0)][["position", "skill"]].values))
    assert hits == {("DL", "launch"), ("WR", "top_speed")}
    nt = load("t2_carryover_notrunc")
    m = base.merge(nt, on=["position", "skill"], suffixes=("", "_nt"))
    for pos, sk in hits:
        row = m[(m.position == pos) & (m.skill == sk)].iloc[0]
        assert round(row.r, 2) == round(row.r_nt, 2) and row.q_nt < 0.05
    # DB cells move slightly (truncated reps are DB back-pedals) but none becomes a hit
    assert not ((m.q_nt < 0.05) & ~m.apply(lambda r: (r.position, r.skill) in hits, axis=1)).any()


def test_figures_present_and_synced():
    for i, n in enumerate(["fig1_movement_transfer_map", "fig2_reliability_vs_transfer", "fig3_drill_vs_game_overlay",
                           "fig4_incremental_value_forest", "fig5_indy_vs_sunday_scouting", "fig6_data_audit_traps"], 1):
        a, b = ROOT / "figures" / f"{n}.png", ROOT / "docs" / f"{n}.png"
        assert a.exists() and b.exists(), n
        assert a.read_bytes() == b.read_bytes(), f"docs/{n}.png differs from figures/"
        assert a.stat().st_size > 100_000


# ------------------------------------------------------------------ writeup <-> data
def test_writeup_word_limit():
    assert len(WRITEUP.split()) <= 2000, len(WRITEUP.split())


def test_writeup_carryover_headlines():
    t2 = load("t2_carryover").set_index(["position", "skill"])
    for pos, sk in [("DL", "launch"), ("WR", "top_speed")]:
        r = t2.loc[(pos, sk)]
        s = f"r = {r.r:.2f} [{r.lo:.2f}, {r.hi:.2f}], q = {r.q:.3f}, n = {int(r.n)}"
        assert s in WRITEUP, s
    ok = t2.dropna(subset=["r"])
    assert f"only two have CIs above zero" in WRITEUP and int((ok.lo > 0).sum()) == 2
    assert f"Median carry-over is **{ok.r.median():.2f}**" in WRITEUP
    assert f"{int((ok.r.abs() < 0.15).sum())} of {len(ok)} cells have |r| < 0.15" in WRITEUP
    gm = load("t2_carryover_gamemean").set_index(["position", "skill"])
    dl, wr = gm.loc[("DL", "launch")], gm.loc[("WR", "top_speed")]
    assert f"DL {dl.r:.2f} [{dl.lo:.2f}, {dl.hi:.2f}], WR {wr.r:.2f} [{wr.lo:.2f}, {wr.hi:.2f}]" in WRITEUP
    sd = load("t2_carryover_skilldrills_only").set_index(["position", "skill"])
    assert f"shrink to {sd.loc[('DL', 'launch'), 'r']:.2f} (DL) and {sd.loc[('WR', 'top_speed'), 'r']:.2f} (WR)" in WRITEUP


def test_writeup_reliability_headlines():
    t1 = load("t1_reliability")
    big = t1[t1.cross_players >= 30]
    assert len(big) == 28
    assert f"median cross-drill reliability is **{big.cross_sb.median():.2f}**" in WRITEUP
    assert f"{int((big.cross_sb >= 0.5).sum())} cells reach" in WRITEUP


def test_writeup_drill_level_counts():
    for s in ["**27 transferable skills**", "**36 drill-specific signals**", "**36 Indy-only traits**", "**136 drill-specific tricks or noise**"]:
        assert s in WRITEUP, s
    dt = load("drill_transfer")
    w = dt[(dt.position == "WR") & (dt.skill == "top_speed") & (dt.drill == "FORTY_YARD_DASH")].iloc[0]
    assert f"game r = {w.transfer_r:.2f} [{w.transfer_lo:.2f}, {w.transfer_hi:.2f}], n = {int(w.transfer_n)}" in WRITEUP
    assert f"(consistency {w.cons_r:.2f})" in WRITEUP
    for pos, n in dt.groupby("position").size().items():
        k = int(((dt.position == pos) & (dt.transfer_lo > 0)).sum())
        assert f"| {pos} | {k} of {n} |" in WRITEUP, pos


def test_writeup_incremental_and_partials():
    t3 = load("t3_incremental").set_index(["outcome", "base", "test"])
    a = t3.loc[("rec_sep", "A", "cross_class")]
    b = t3.loc[("rec_sep", "B", "cross_class")]
    assert f"ΔR² = {f2(a.delta)} [{f2(a.lo)}, {f2(a.hi)}] over A and {f2(b.delta)} [{f2(b.lo)}, {f2(b.hi)}] over B" in WRITEUP
    up = load("t3_partials")
    assert len(up) == 36
    assert f"minimum q = {up.q.min():.2f}" in WRITEUP
    top = up.sort_values("p").iloc[0]
    assert f"r = {top.r:.2f} [{top.lo:.2f}, {top.hi:.2f}], p = {top.p:.3f}" in WRITEUP


def test_writeup_scouting_names_and_values():
    sc = load("scouting")
    for name in ["Jose Ramirez", "Derius Davis", "Will Campbell", "Blake Freeland", "Calen Bullock", "Kamari Lassiter"]:
        row = sc[sc.display_name == name].iloc[0]
        assert name in WRITEUP
        i = WRITEUP.index(name)
        assert f2(row.resid_z) in WRITEUP[i:i + 60], (name, f2(row.resid_z))
