# Movement Vocabulary: Does the Combine Measure Repeatable Movement Skills or Drill-Specific Tricks?

*Six movement primitives measured the same way at Indianapolis and on Sundays, for 510 prospects from the 2023–2025 draft classes*

## 1. The scouting question

Every February, scouts watch prospects explode, plant, flip their hips and mirror, and each drill is graded on its own. A coach's question is simpler: **is that one movement skill that will show up on Sundays, or a trick that only exists inside one drill?**

We answer it with a *movement vocabulary*: six primitives that coaches already use, computed with the **same code, the same smoothing and the same units** in all 6,310 Combine drill reps and 205,356 NFL snaps from the 2023–2025 seasons. Then we run three tests a front office would ask for:

1. **Reliability.** Does a player show the same primitive across attempts and across *different* drills?
2. **Carry-over.** Does a player's Combine primitive predict *the same primitive* in his NFL snaps?
3. **Incremental value.** Does it predict role outcomes *beyond* the stopwatch, body size and draft slot? We train on the 2023+2024 classes and test on the unseen 2025 class.

**The short answer:** most primitives are repeatable traits, but only two carry over to games after we control for size. Those two are **DL Launch Burst** and **WR Top-End Speed**. None adds predictive value beyond the stopwatch and the draft board. Combine tracking shows *how* a player moves, not yet *who* wins.

## 2. Data and four traps we fixed first

The four traps below would quietly corrupt any Combine-vs-game comparison (Figure 6):

- **`dis` in `combine_tracking.csv` is not x/y distance.** Its relation to the frame-to-frame x/y step is non-linear, and Σdis/Σstep is 0.60–0.62 in every year. We drop it and **rebuild every kinematic quantity from x, y at 10 Hz**. Our derived speed matches the vendor speed at r = 0.989.
- **`a` is an unsigned magnitude**, so it cannot tell braking from accelerating. From smoothed trajectories we derive *signed* tangential acceleration (dv/dt) and lateral acceleration (v × a / |v|). Heading is masked below 0.5 yd/s. **Check:** our game Launch Burst correlates **r = −0.75** with NGS `player_get_off` across 114 DL players. That independently confirms the signed acceleration.
- **The 2024 DB back-pedal (45°) reps are truncated** to a median of 6.0 s, against 11.6 s in 2023 and 10.1 s in 2025. We flag all 99 of them and re-run every test without them. The headline numbers are unchanged to two decimals.
- **The 2025 Combine coordinates are off the 1/60-yard grid.** 99.4% (2023) and 99.3% (2024) of x values sit on that grid, against 0.01% in 2025, which points to different processing. We z-score every primitive within drill × year. We also normalise spelling variants (`PASS_PRO-MIRROR_DRILL`, `LINE`, `SPEED_OUT_LEFT` and others), label left/right reps, and exclude BALL rows from kinematics.

Cleaning all 22.65M game-tracking rows (Polars, chunked by game) takes about 13 seconds.

## 3. The vocabulary

| Primitive | Definition (identical for Combine and game) | Reliable across drills?¹ | Carries over to games?² | Adds value beyond stopwatch + draft?³ |
|---|---|---|---|---|
| Launch Burst | peak dv/dt, first 1.0 s after onset/snap | DB 0.53, DL 0.47, WR 0.65 | **DL r = 0.32 [0.18, 0.47]** | No |
| Top-End Speed | peak 0.5-s sustained speed | DL 0.84, DB 0.60, WR 0.57 | **WR r = 0.30 [0.10, 0.47]** | No |
| Hard Braking | peak −dv/dt while moving ≥ 1 yd/s | DL 0.75, OL 0.58, DB 0.50 | none | No |
| Turn Sharpness | peak lateral accel. while moving ≥ 2 yd/s | WR 0.49, DL 0.47 | TE 0.37 (q = 0.27) | No |
| Re-Acceleration | peak dv/dt within 1 s after a ≥ 1.5 yd/s speed dip | weak (≤ 0.34) | none | No |
| Lateral Quickness | peak 0.5-s lateral speed (lateral drills; sideline-to-sideline in games) | DL 0.72, DB 0.52 | none | No |

*Table 1. ¹Spearman-Brown split-half across* different *drills. ²Partial r given height, weight and draft class; bold = Benjamini-Hochberg q < 0.05. ³ΔR² CI includes or lies below 0 in both the cross-class test and CV.*

Game values come from role snaps only: routes for WR/TE, pass coverage for DB, pass protection for OL, pass rush for DL. We remove alignment, route, coverage, formation, down and season effects with a per-position regression. Combine drills are max-effort, so a player's game value is his **near-max effort**: the 90th percentile of his context-adjusted per-snap peaks, shrunk toward the position mean with empirical Bayes. The game measures have a median split-half reliability of 0.61.

## 4. Test 1: the Combine measures real, repeatable traits

![Figure 1](fig1_movement_transfer_map.png)
*Figure 1. Movement Transfer Map: (A) reliability, (B) carry-over, (C) value beyond stopwatch + draft slot. 95% bootstrap CIs; ** q < 0.05.*

Across the 28 position × primitive cells with ≥ 30 players, the median cross-drill reliability is **0.47**, and 9 cells reach ≥ 0.50. DL movement is the most trait-like: Top-End Speed 0.84 [0.79, 0.89], Hard Braking 0.75 [0.63, 0.82] and Lateral Quickness 0.72 [0.57, 0.81]. Inside a single drill, attempt-to-attempt agreement is best for top speed (0.36–0.61). Re-Acceleration is the noisiest primitive everywhere. For tight ends (n = 42) every cross-drill CI includes zero, so TE drills disagree with each other.

**For coaches:** a DL's burst, speed and braking in one drill predict the other drills. For TEs, watching more than one drill matters.

## 5. Test 2: only two primitives survive the trip to Sunday

![Figure 3](fig3_drill_vs_game_overlay.png)
*Figure 3. Illustration of the two significant carry-overs. Players were chosen by joint rank on 40-yard z, all-drill z and game value. They are examples, not evidence.*

Of 29 testable cells, **only two have CIs above zero, and both survive FDR**:

- **DL Launch Burst → game Launch Burst: partial r = 0.32 [0.18, 0.47], q = 0.014, n = 114.** YaYa Diaby is the example: his 40-yard start is +1.68 SD, and his pass-rush snaps build speed visibly faster than the DL interquartile band.
- **WR Top-End Speed → game top speed: r = 0.30 [0.10, 0.47], q = 0.032, n = 102.** Arian Smith (+1.35 SD in the 40) holds speed past the WR median on GO routes.

The median carry-over is **0.00**, and 20 of 29 cells have |r| < 0.15. Size matters here. Before controlling for height and weight, DL Top-End Speed, Braking and Turn Sharpness look transferable (raw r 0.24–0.29), but each drops to about 0 (−0.09 to −0.02). Most of the apparent movement transfer along the DL is lighter edge players being lighter.

Both hits survive dropping the truncated reps unchanged. With skill drills only (no 40, shuttle or 3-cone), they shrink to 0.28 (DL) and 0.25 (WR), and their CIs stay above 0.

![Figure 2](fig2_reliability_vs_transfer.png)
*Figure 2. 235 drill × primitive combinations: agreement with the player's other drills vs game carry-over.*

At drill level (Figure 2), 27 of 235 combinations are both consistent (r > 0.3) and transferable (r > 0.15). Examples are the DL 40-yard top speed (game r = 0.41 [0.23, 0.62]), the WR GO route (0.41 [0.23, 0.55]) and TE hook and flat route turns (0.36, 0.34). Another 36 are **Indy-only traits**: repeatable but invisible in games. The remaining 136 are **drill-specific tricks or noise**.

## 6. Test 3: no value beyond the stopwatch and the draft board

![Figure 4](fig4_incremental_value_forest.png)
*Figure 4. ΔR² from adding the six primitives (ridge; 2023+2024 → 2025 and 20× repeated 5-fold CV).*

We predicted role outcomes from (A) the stopwatch plus size, then (B) A plus draft slot, and finally added the six primitives:

- **WR/TE separation at throw:** adding primitives *hurts* on the 2025 class, with ΔR² = −0.11 [−0.27, −0.00] over A and −0.09 [−0.26, +0.04] over B. CV agrees (−0.04, −0.03).
- **DL pressure rate:** CV ΔR² = +0.03 [−0.01, +0.08] over the stopwatch alone and +0.01 [−0.05, +0.07] once draft slot is in. Every model fails on the 2025 class (R² ≈ −1.9), because rookie-only rates sit far from the multi-season training rates.
- **OL pressure allowed, DB start rate, all-position start rate, WR/TE EPA per route:** every ΔR² CI includes zero. Draft slot dominates start rate (CV R² 0.51 with draft slot, 0.03 without).

None of the 36 single-primitive partial correlations survives FDR (minimum q = 0.24). The strongest is Turn Sharpness with start rate across all positions (r = 0.12 [0.01, 0.22], p = 0.007).

**For coaches:** the stopwatch and the draft board already contain what Combine movement tracking can tell you about NFL production. Its value is in *profiling* how a player wins, not in re-ranking the board.

## 7. Indy ≠ Sunday: the scouting list

![Figure 5](fig5_indy_vs_sunday_scouting.png)
*Figure 5. NGS athleticism percentile vs out-of-fold outcome residual from a stopwatch + size + draft-slot model.*

**Hidden gems** were modest testers who beat their expectation:

- **DL:** Jose Ramirez (2023, #196; +2.64 SD in pressure rate), Lonnie Phelps (2023, UDFA; +2.04), Javon Solomon (2024, #168; +1.70)
- **OL:** Matthew Jones (2024, UDFA; +2.21 in pressure avoided), Matt Lee (2024, #237; +2.06), Sedrick Van Pran-Granger (2024, #141; +2.06)
- **WR:** Derius Davis (2023, #125; +3.85 in separation), Tahj Washington (2024, #241; +1.63)
- **TE:** Tanner McLachlan (2024, #194; +1.91)
- **DB:** Calen Bullock (2024, #78; +1.85 in start rate) and Kamari Lassiter (2024, #42; +1.49)

**Workout warriors** were elite testers (≥ 75th percentile) who missed their expectation:

- **OL:** Blake Freeland (2023, #106; −1.90) and Will Campbell (2025, #4; −1.80)
- **TE:** Jaheim Bell (2024, #231; −1.98) and Terrance Ferguson (2025, #46; −1.73)
- **DB:** Maxwell Hairston (2025, #30; −1.61) and Julius Brents (2023, #44; −1.53)
- **WR:** KeAndre Lambert-Smith (2025, #158; −1.48)
- **DL:** Marshawn Kneeland (2024, #56; −1.11)

Four of the eight warriors are 2025 rookies, so their verdicts are provisional.

The transferable-primitive composite does **not** significantly explain these residuals at any position (DL r = 0.17, p = 0.10; all others |r| ≤ 0.13). Gems beat expectation for reasons the Combine does not record, such as technique, processing and scheme fit. That is exactly where film should take over.

## 8. What a coaching staff can use

1. **Trust two Combine movement signals:** DL Launch Burst and WR Top-End Speed carry over to games.
2. **Correct for size first.** Most raw DL movement transfer is body weight.
3. **Use reliable-but-non-transferring measures (DL braking, DB launch) as profiles, not grades.**
4. **Don't re-rank the board on Combine movement data**, because the 2025 class did not reward it.

## 9. Limitations and honesty notes

- **Analytic choice made after a first look:** the first game measure was the per-snap *mean*. We switched to *near-max effort* because Combine drills are max-effort. With the mean, the two hits weaken (DL 0.19 [0.04, 0.34], WR 0.23 [0.04, 0.40]) and lose FDR significance. Readers should weigh that.
- The 2025 class has one season, and outcome samples are small (28–37 players per position on the cross-class test).
- Outcome proxies are imperfect. The data has no targeted-defender field, so DB is measured by start rate. Separation reflects route mix. Re-Acceleration rarely has enough break events.
- These are associations, not causal effects. Only players with NFL tracking appear in this data (survivorship).

## 10. Reproducibility and AI disclosure

One public notebook reproduces every number and figure from the raw competition files in about 3 minutes. It runs with 0 errors and 0 warnings, is deterministic, and is seeded at 2027. CIs are percentile bootstraps over players (B = 1,000). *AI disclosure:* an AI coding assistant helped write code and draft text. The author reviewed all analysis choices and interpretations, and the notebook produced every number.
