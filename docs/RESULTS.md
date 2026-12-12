# Results

Headline findings, reproducible from this repo on StatsBomb open data
(216 matches: Bundesliga 23/24, World Cup 2022, Euro 2024, Ligue 1 22/23,
La Liga 20/21 — 487,496 scored actions, 233 players with ≥400 actions).

> **Rebuilt 2026-12-12.** All numbers below come from a clean end-to-end
> rebuild. It changed several headline figures, for three reasons:
> (1) the previously committed data predated the July position-mapping fix
> (wide midfielders were still CM); (2) shot outcomes were never stored in
> `events.parquet`, so every earlier "goals+assists" figure was **assists
> only**; (3) v5 now links assists and faced-shot xG by event id. On its own,
> (3) barely moves v5 (rank ρ 0.999 vs the old minute join, same top 40).
> VAEP retraining under current library versions also shifts ΔP (rank ρ 0.89
> vs the previous run on identical actions). Competence now also counts
> actions from substitute appearances (lineups give a position only to
> starters; subs take the player's modal position, as in v3), restoring the
> full 233-player pool, and is shrunk by each player's total action count
> so thin samples can't top the table (see "Small-sample shrinkage" below).

## The headline: SKM measures position competence, not attacking intent

The founding thesis was to reward **position-specific competence and match
context**, not goals+assists. v1–v3 (below) are the value-construction
pipeline; **v4 competence is the metric that finally delivers the thesis**,
and **v5 layers decisive-action + match context on top of it**.

| Layer | Role | Headline result |
|---|---|---|
| **v4 — Competence** | **BASE** | Each action scored vs positional-peer expectation for that type. **ρ(competence, goals+assists) = +0.03** — decoupled from output. Kanté ranks 18th with *zero* goals or assists; top-40 holds 6 centre-backs vs VAEP's 5 and G+A's 0. |
| **v5 — Contextual** | on v4 | Context-weighted decisive actions (low-xG & comeback/late/knockout weighted up) + press-breaking + match importance (opponent strength × competition stage). ρ(v5, goals) = −0.01 — decisive rewarded *within context*, not by tally. |

See "Position competence vs traditional metrics" below for the full comparison.

## The value pipeline underneath (v1–v3)

| Version | Formula | What it adds |
|---|---|---|
| **v1 — SKM-Chance** | `ΔP × (1 + 0.3·D + 0.3·C + 0.3·R)` | Action-level value beyond outcomes: difficulty, context, role |
| **v1.5 — Adjusted SKM** | `× position_w × role_w × game_state_w × sequence_w` | Modest, disclosed priors for position fit, leverage, and chain credit |
| **v2 — Moment credits** | `α·own_value + (1−α)·share·moment_value` | Rolls actions into ~68k moments; shares credit across involved players |
| **v3 — Position-normalized** | z-score of v2 within primary position group | Compares players to positional peers, not the whole league |

## Validation targets

The project set two falsifiable targets before running any position-level fix:

| Target | v1 | v2 | v3 | Met? |
|---|---|---|---|---|
| ρ(SKM, ΔP) < 0.99 (not a VAEP clone) | 0.996 | 0.959 | **0.885** | ✅ |
| ρ(SKM, progressive actions/90) > 0 (doesn't punish structural work) | −0.13 | −0.21 | **+0.07** | ✅ |

v2 alone did not pass the second target — moment-sharing by touch share
initially made it *worse* by channeling value toward attackers present in
shot-ending moments. The fix wasn't a tuned parameter; it was pre-registered:
compare players within their position group. v3's correlation is barely
positive, stated honestly rather than inflated, but the sign flip is real
and the position leaders are face-valid: ball-playing centre-backs
(Young-Gwon Kim, Koulibaly, Orban), Remo Freuler at DM, Yann Sommer at GK.

**But v3 wasn't enough** — tested on the full 2015/16 Premier League, it
still buried N'Golo Kanté (v1 #151 → v3 #93), because position-normalization
re-ranks an offense-skewed value; it can't manufacture the defensive value
the base signal never measured. That failure is what motivated v4.

## Position competence vs traditional metrics

v4 competence scores each action against what a positional peer does with
that action type. On the 216-match sample it is genuinely decoupled from
output, and surfaces the role-competent defenders and ball-winners that
outcome metrics miss:

| Competence vs… | Spearman ρ |
|---|---|
| Goals + Assists /90 | **+0.03** |
| Assists /90 | −0.00 |
| xG /90 | +0.12 |
| Progressive actions /90 | +0.25 |
| VAEP ΔP /90 | +0.40 |
| SKM v1 /90 | +0.38 |

**Who each metric's top-40 rewards** (position mix — regenerate with
`python scripts/make_position_balance_chart.py`):

| Metric | Attackers (W+ST) | Defenders (CB+FB) | Midfield (DM+CM+AM) | GK | of which CB |
|---|---|---|---|---|---|
| Goals+assists /90 | 29 | 5 | 6 | 0 | 0 |
| VAEP ΔP /90 | 15 | 12 | 10 | 3 | 5 |
| **Competence (v4)** | **15** | **15** | **10** | 0 | **6** |

The sharpest single number is the last column: ranking by output puts **no**
centre-back in the top 40, VAEP five, competence **six**. The gap to VAEP
is narrower than earlier (stale) data showed: both top 40s hold 15
attackers; competence holds three more defenders and no goalkeepers.

> **Why G+A is ranked per 90 here.** Raw goals+assists cannot rank this sample.
> 98 of the 233 qualified players have zero G+A and **17 are tied at exactly 2**,
> so a "top 40 by G+A total" breaks large ties arbitrarily and
> its position mix reflects the tie-break, not the football. Per-90 is
> continuous, ties-free, and the like-for-like comparison against VAEP /90.

The "uncovered" players — high competence, **zero** goals+assists — include
Kanté (18th of 233), Reijnders (22nd), Kovačić (24th), Orban (37th) and Süle
(41st), tied last by output. Van Dijk (62nd) and Rüdiger (69th) sit
mid-table rather than near the top.

**Small-sample shrinkage.** Without it, Doku ranked **1st** on ~400 actions
(mostly World Cup substitute appearances) on a handful of elite take-ons.
Competence is now multiplied by n / (n + 400) over the player's actions. K
was chosen on held-out data: split the games in half, score one half,
predict the other half's raw competence. K = 400 beat no player-level
shrinkage on 4 of 4 random splits (Spearman +0.007 to +0.035) and beat
raising the per-action-type threshold instead (+0.005 to +0.017). Doku now
ranks 6th and Messi (10,710 actions) 1st. The held-out correlation itself is
only ~0.29: half a sample predicts the other half's competence weakly, so
individual ranks carry real noise. On the same PL 2015/16 that buried Kanté in v3,
competence lifts him to **#24**.

**Honest caveats:** the very top-10 is still winger-heavy (elite dribblers
score high vs winger peers — but with ρ(goals)≈0 it's competence, not intent);
competence still correlates 0.40 with VAEP (a role-relative lens *on*
possession value); goalkeepers rank via distribution. It is not claimed to
beat VAEP/xT on any task — it answers a different question (role competence).

v3 is dimensionless (peer-relative) by design — cross-position magnitude
comparisons should use v2.

## Real video intelligence: does defender geometry matter?

StatsBomb 360 freeze-frames give real player positions extracted from
broadcast video at each event — not a hypothesis, a measurement. Refitting
the difficulty model with real defender distances instead of a binary
"under pressure" flag:

| Difficulty model | Held-out AUC (42 unseen matches) |
|---|---|
| Event-only (pressure flag, location, distance) | 0.690 |
| **+ 360 defender geometry** | **0.829** |

Propagating that improved difficulty through the full metric shifts rankings
in a specific direction: congestion midfielders who execute under real
pressure rise (Schick, Gündoğan, Mac Allister, Rodri), while wide players
who receive passes in space fall (Doku, Carrasco, Ziyech). The event-only
model had been systematically over-crediting touchline space.

## A metric-auditing example

Every rebuild is a chance to find bugs, not just tune numbers. One real one:
StatsBomb's open data includes penalty shootouts as a fifth match period,
but VAEP's "does this improve scoring probability over the next *k*
actions" framing is undefined there — no future actions exist after a
shootout kick. Before this was caught, the pipeline assigned roughly **−3.7
SKM to a scored shootout penalty**, docking Ronaldo and Messi for winning
shootouts. Shootout actions are now excluded from scoring; the fix is one
line and disclosed here rather than quietly patched.

## Worked example

[docs/WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) walks one real action —
a Kondogbia pass under pressure in the 78th minute of a tied La Liga
match — through every component of the v1 formula, and contrasts it with
a routine pass carrying nearly identical raw ΔP.

## v6 Phase 2: SKM-AQ (situational expectation), a negative result

SKM-AQ (`skm.models.action_quality`) replaces competence's bucket mean with
a learned, out-of-fold expectation: ΔP − E[ΔP | pre-action context]. The
context is location, distance and angle to goal, clock, score difference,
pressure / 360 defender counts and position. The test was whether AQ makes
player scores more reliable. Method: split games in half (4 seeds), take
players with ≥100 actions in each half, and correlate the two halves
(`scripts/aq_reliability.py`):

| Metric | Pooled | Within position |
|---|---|---|
| Competence (z-scored, current default) | 0.265 | 0.252 |
| Competence, rank-based (`--rank-based`) | 0.426 | 0.407 |
| SKM-AQ situation, raw residual | 0.122 | 0.106 |
| SKM-AQ situation, ranked within (position, type) | 0.420 | 0.411 |
| Rank by action type only (no position bucket) | 0.784 | 0.407 |

**Findings.**
* **The situation model adds no reliability.** Ranked AQ (0.411) is level
  with rank-based competence (0.407), and the raw residual is worse than
  either, because shot residuals dominate it.
  * `decision` and `execution` feature sets were worse still (pooled: 0.06 /
    0.07 raw, 0.40 / 0.25 ranked).
  * At this sample size (216 games), knowing the situation does not separate
    players better than knowing their position and action type.
* **Rank-based scoring is the real lever.** It is more reliable than the
  z-scored default within position, not just pooled (0.41 vs 0.25).
* **Pooled reliability can mislead.** Ranking by action type alone looks
  very reliable (0.78), but its top 40 is 32 centre-backs and 7 goalkeepers.
  It measures a player's job, not how well they do it, and within position it
  falls to the same 0.41. Report reliability within position from now on.

SKM-AQ stays in the codebase as an experimental module. It is not used in any
score. Validating against an independent label (PFF FC's per-event player
grades for WC 2022; see [PFF_WC2022.md](PFF_WC2022.md)) is the test that
matters next, since reliability alone can't tell skill from a stable bias.

## What's still open

- **v3's progressive correlation is barely positive** (+0.07), not strongly
  so. The next lever is moment-type value weighting, not more tuning.
- **Expert-preference calibration** is scaffolded (Bradley-Terry reward
  model over pairwise moment judgments) but unfit — it needs real labeled
  comparisons, which only a human annotator can produce.
- **Off-ball involvement** (pressing, decoy runs) isn't credited yet;
  StatsBomb 360 only samples positions at event time, not continuously.
- **The open sample mixes club and tournament contexts.** v5 weights
  knockout stages and opponent strength, but Tier 3 external benchmark
  coverage (FotMob ratings) is limited to the Bundesliga slice.

See [SKM_MARKET_POSITIONING.md](SKM_MARKET_POSITIONING.md) for what SKM
does and doesn't claim, and [CASE_STUDIES.md](CASE_STUDIES.md) for
player-level narratives.
