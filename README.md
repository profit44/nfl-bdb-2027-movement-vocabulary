# Movement Vocabulary: Repeatable Skills vs Drill Tricks at the NFL Combine

**NFL Big Data Bowl 2027, Open Track.** Does the NFL Scouting Combine measure repeatable movement skills, or drill-specific tricks?

We measure six movement primitives (Launch Burst, Top-End Speed, Hard Braking, Turn Sharpness, Re-Acceleration, Lateral Quickness) with the same code, smoothing and units in 6,310 Combine drill reps and 205,356 NFL snaps from the 2023-2025 seasons, then test reliability, Combine-to-game carry-over, and incremental value on the unseen 2025 draft class.

## Headline findings

- **Repeatable at Indy:** across the 28 position x primitive cells with >= 30 players, median cross-drill reliability is **0.43**, and 9 cells reach >= 0.50. DL Top-End Speed is the most trait-like (0.84 [0.79, 0.89]).
- **Only two primitives carry over to Sunday after controlling for size:** DL Launch Burst (partial r = 0.32 [0.18, 0.47], q = 0.014, n = 114) and WR Top-End Speed (r = 0.30 [0.10, 0.47], q = 0.032, n = 102).
- **Drill level (Figure 2):** of 235 drill x primitive combinations, 27 are transferable skills, 36 are drill-specific signals (predict games but disagree with the player's other drills), 36 are Indy-only traits, and 136 are drill-specific tricks or noise. The strongest single-drill carry-over is WR Top-End Speed in the 40-yard dash (game r = 0.52 [0.37, 0.65], n = 90).
- **No incremental value** beyond the stopwatch, size and draft slot on the 2025 class or in repeated CV.
- **Scout drill card:** 26 combinations have a carry-over 95% CI above zero (DL 14 of 52, WR 7 of 66, TE 3 of 29, DB 2 of 46, OL 0 of 42). See [docs/SCOUT_DRILL_CARD.md](docs/SCOUT_DRILL_CARD.md).

## Links

- Competition: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027
- Writeup: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/writeups/movement-vocabulary-repeatable-skills-vs-drill (source: [docs/KAGGLE_WRITEUP.md](docs/KAGGLE_WRITEUP.md))
- Public notebook: https://www.kaggle.com/code/bambangbayuaji/movement-vocabulary-nfl-big-data-bowl-2027 (source: [notebooks/movement_vocabulary_bdb2027.ipynb](notebooks/movement_vocabulary_bdb2027.ipynb))

## Repository layout

| Path | Contents |
|---|---|
| `src/clean_data.py` | Clean data layer; handles the four verified data traps (Figure 6) |
| `src/extract_skills.py` | Six primitives, computed identically for Combine and game tracking |
| `src/modeling.py` | Test 1 reliability, Test 2 carry-over (+ sensitivity runs), Test 3 incremental value, scouting residuals |
| `src/make_figures.py` | Figures 1-6 (300 DPI) and the scout drill card |
| `results/` | All result tables (CSV), `figure_facts.json`, `scout_drill_card.{csv,md}` |
| `figures/`, `docs/` | Figures; `docs/` also holds the writeup and scout drill card |
| `tests/test_consistency.py` | Data invariants and writeup-to-data consistency checks |

## Reproduce

The competition data is not redistributed here. Download it from Kaggle and place it so that `src/config.py` finds it (on Kaggle: `/kaggle/input/nfl-big-data-bowl-2027`; locally: `/workspace/nfl-bdb-2027-audit/mirror/nfl-big-data-bowl-2027`, or set `BDB_ROOT`).

```bash
pip install polars numpy scipy scikit-learn matplotlib pandas pyarrow pytest
cd src
python clean_data.py
python extract_skills.py
python modeling.py
python make_figures.py
cd ..
python -m pytest -q tests
```

The notebook runs the same pipeline end to end in about 3 minutes. Everything is seeded at 2027; confidence intervals are percentile bootstraps over players (B = 1,000).

## Verification

`tests/test_consistency.py` checks table shapes, no unexpected NaNs, CI ordering, recomputed Benjamini-Hochberg q-values, the four Figure 2 quadrant counts (27 / 36 / 36 / 136 = 235), the scout drill card, sensitivity runs, figure sync between `figures/` and `docs/`, the 2,000-word writeup limit, and that the headline numbers quoted in the writeup match the result tables.

## License

MIT
