# The Elite Attacker Paradox — results (SKM-Lite, OpenPlay 2023/24–2025/26)

This executes the pre-registered design in
[`ELITE_ATTACKER_STUDY.md`](ELITE_ATTACKER_STUDY.md). The deviations from
it are listed in §5.

> Only cohort-level aggregates are reported here. OpenPlay's provenance is
> unverified (see [`OPENPLAY_AUDIT.md`](OPENPLAY_AUDIT.md)), so no player-level
> ranking is published, and the data stays out of git.

Reproduce:

```bash
python -c "from skm.study import attackers as st; st.build_all(); st.value_stage(); st.players_stage()"
```

```bash
python scripts/run_attacker_study.py            # 2000 club-clustered bootstrap draws
```

## 1. Sample

| | |
|---|---|
| Competitions | Premier League, La Liga, Bundesliga, Serie A, Ligue 1, Champions League |
| Seasons | 2023/24, 2024/25, 2025/26 |
| Games / actions | 5,758 / 9,220,840 SPADL actions |
| Eligible attacker-seasons | 1,575, covering 925 players at 119 clubs (≥900 domestic minutes in ST, W or AM) |
| By role | W 638, ST 612, AM 325 |

| Cohort | Definition | Attacker-seasons | Clubs |
|---|---|---|---|
| A | Top 6 PL clubs by pre-season Elo, each season | 98 | 8 (Arsenal, Aston Villa, Chelsea, Liverpool, Man City, Man United, Newcastle, Tottenham) |
| B | Real Madrid, Barcelona, Bayern, PSG | 69 | 4 |
| C | Rest of the PL | 246 | 21 |
| D | Rest of the other four leagues | 1,162 | 90 |

All confidence intervals are 95% bootstrap intervals clustered by club within
cohort, from 2,000 draws. H2 and H5 are primary and Holm-corrected together;
H1, H3 and H4 are exploratory and Holm-corrected as a separate family.

## 2. Verdicts

| Hypothesis | Result | Verdict |
|---|---|---|
| **H2** Superclub attackers execute better under comparable conditions (primary) | A − B mean SKM-AQ per action −0.0002 [−0.0011, +0.0009], Holm p = 1.0. Per 90: −0.035 [−0.072, +0.003] | **Not supported.** No detectable A–B gap in execution. The rank-based re-run (§6) tilts towards A, but the gap is not significant after the dominance adjustment. |
| **H5** AQ more stable domestic ↔ UCL than output (primary) | Within-player ρ: AQ/90 0.20 [0.09, 0.29], xG+xA/90 0.57 [0.48, 0.63]. Difference −0.37 [−0.45, −0.27] | **Falsified.** AQ is *less* portable than xG+xA. Rank-based AQ (§6) is as portable, 0.52, but not more. |
| H1 PL attackers face harder conditions | Opponent Elo: PL +85 [+76, +93] (rated opponents only: +77 [+72, +83]). Difficulty D: +0.024 [+0.008, +0.038]. E[ΔP\|X]: PL +0.0002 [+0.0001, +0.0004], i.e. *easier* | **Supported** on opponent strength and D (Holm p ≤ 0.02). The situational expectation points the other way. |
| H3 Team strength inflates output relative to AQ | ρ(team Elo, pct(npG+A) − pct(AQ)) +0.28 [+0.21, +0.34]; with xG+xA +0.27 [+0.20, +0.32]; ρ(team Elo, opportunity/90) +0.50 [+0.41, +0.58] | **Supported** (Holm p < 0.001). |
| H4 PL has more depth, superclubs a higher top tier | PL − non-PL AQ/90 median +0.009 [−0.009, +0.032]; P95 +0.023 [−0.025, +0.053] | **Falsified as stated.** The two differences have the same sign, and neither CI excludes 0. The descriptives below still point towards "depth vs ceiling". |

### What the numbers say

- **The Premier League is harder.** PL attackers face opponents about 80 Elo
  points stronger and take on slightly harder actions. This holds after
  dropping opponents whose Elo was imputed.
- **Strong teams manufacture output.** The stronger an attacker's team, the
  more their npG+A and xG+xA rank above their execution rank (ρ ≈ 0.28). Opportunity volume (expected value of
  the situations a player acts in, per 90) tracks team Elo at ρ = 0.50.
- **On output, superclub attackers clearly beat top-6 PL attackers; on
  execution they don't.** Mean within-season percentiles:

  | Metric | A | B | C | D |
  |---|---|---|---|---|
  | npG+A /90 (M0) | 0.65 | 0.87 | 0.46 | 0.48 |
  | npxG+xA /90 (M1) | 0.69 | 0.87 | 0.48 | 0.47 |
  | xT /90 (M2) | 0.63 | 0.68 | 0.51 | 0.48 |
  | VAEP /90 (M3) | 0.64 | 0.75 | 0.51 | 0.47 |
  | Competence, v4 (M4) | 0.59 | 0.48 | 0.55 | 0.48 |
  | Competence, rank-based (M4r) | 0.58 | 0.38 | 0.57 | 0.49 |
  | SKM-AQ /90 (M5) | 0.56 | 0.60 | 0.51 | 0.49 |
  | SKM-AQ per action | 0.56 | 0.59 | 0.51 | 0.49 |

  The B − A output gap (about 0.2 percentile on M0/M1) shrinks to about 0.04
  on AQ. Role-stratified A − B gaps on M0, M1 and M3 all exclude 0 in B's
  favour; on AQ they do not.
- **Ceiling vs depth, descriptively.** The best attacker per club has a
  median AQ/90 of 0.40 at the four superclubs against 0.21 at cohort-A clubs.
  The PL's top-10% AQ attackers are spread more widely: its four
  highest-Elo clubs hold 18% of them, against 31–35% in each of the other
  leagues. The pre-registered test (the sign of the median and P95
  differences) does not support the claim.

## 3. The measure is the problem

H2's null and H5's falsification can't be read as "superclub and PL
attackers execute equally well" or "context adjustment doesn't port".
Season-level SKM-AQ is too noisy to carry either claim:

| Metric | Season-to-season ρ (n = 606 pairs) | Domestic ↔ UCL ρ (n = 293) |
|---|---|---|
| xT /90 | 0.83 | — |
| npxG+xA /90 | 0.58 | 0.57 |
| Competence, rank-based | 0.46 | 0.53 |
| npG+A /90 | 0.44 | 0.32 |
| VAEP /90 | 0.29 | 0.26 |
| SKM-AQ /90 | 0.19 | 0.20 |
| SKM-AQ per action | 0.16 | — |

- AQ is the least repeatable metric in the study. Its ceiling is set by VAEP
  (ρ = 0.93 with AQ/90), which is itself the second-least repeatable. This
  matches the Phase 2 reliability result in [`RESULTS.md`](RESULTS.md):
  raw AQ split-half reliability was 0.11 within position.
- **Experiment D (league movers) agrees.** For the 42 PL ↔ top-5 movers,
  pre/post rank agreement is ρ 0.00 for AQ, 0.09 for VAEP and 0.44 for
  xG+xA. The pre-registered success criterion (AQ has a lower movers' error
  than M1 and M3) fails.
- **Experiment A.** AQ/90 tracks VAEP/90 (0.93) and barely tracks xG+xA
  (0.15). Partial ρ(AQ, npG+A | VAEP) = −0.23: holding VAEP fixed, higher
  output goes with lower AQ. That is what you'd expect if the expectation
  model absorbs exactly the opportunity that inflates output, which is H3
  again.
- Rank-based competence (M4r) is the one SKM measure that is both stable
  (0.46 across seasons, 0.53 domestic ↔ UCL) and not driven by output
  (ρ with M0 = −0.02). On it, cohort B sits *below* the median (0.38). It
  measures how a player's actions rank within their type, not how much
  value they create, so it rewards reliable execution rather than volume.

**Bottom line.** Opposition is stronger and actions are harder in the
Premier League (H1). Team strength inflates conventional attacker stats
relative to execution (H3). Both hold under SKM-Lite. Whether superclub
attackers are individually better once conditions are matched (H2) can't
be decided with a season-level AQ this noisy. On these data the answer is
"no detectable difference". The claim that context-adjusted quality ports
across competitions better than output (H5) is falsified for SKM-AQ as
built here.

§6 re-runs H2 and H5 on a rank-based, shrunk AQ that is about three times
as repeatable. H5 is still not supported: AQ now ports as well as output,
not better. On H2, top-6 PL attackers edge the superclubs, but most of that
gap is a penalty for team dominance, and it is not significant once that is
adjusted for.

## 4. Robustness

| Minimum domestic minutes | n | H2 A − B (AQ per action) | H5 ρ AQ vs M1 |
|---|---|---|---|
| ≥ 600 | 1,864 | +0.00013 | 0.23 vs 0.57 |
| ≥ 900 (registered) | 1,575 | −0.00015 | 0.20 vs 0.57 |
| ≥ 1,500 | 960 | −0.00044 | 0.21 vs 0.55 |

Neither primary conclusion depends on the minutes threshold.

## 5. Deviations from the pre-registration

1. **SKM-Lite only.** There is no 360 freeze-frame or pressure data, so
   `D_360` and pressure terms are absent. D is the event-only difficulty
   model, fit on left-to-right coordinates with `under_pressure = False`.
2. **Valuation.** VAEP uses socceraction features and HistGradientBoosting.
   It is cross-fit by season: each season is rated by a model trained on 200
   sampled games from each of the other two seasons.
3. **xG** is self-trained on non-penalty shots and cross-fit by season.
   **xA** credits the shot's xG to the passer named on the shot event
   (`related_player_id`); OpenPlay has no assist qualifier.
4. **xT** is a 12×8 grid fit on 2023/24 and applied to all seasons.
5. **SKM-AQ** = VAEP − out-of-fold E[VAEP | the "situation" set: location,
   distance and angle to goal, period, minute, score difference, role, plus
   opponent Elo]. The 360 terms in that set are empty under SKM-Lite. The planned "standardised environment"
   AQ was not built; H2 uses role stratification instead.
6. **Opponent Elo.** BeyondELO pre-match ratings. The source does not rate
   17 club-seasons, mostly promoted sides (Lecce, Monza, Le Havre, St Pauli,
   Luton…), and 11.5% of actions face such an opponent. Their Elo is the
   club's own season mean where it is rated in other matches, otherwise the
   lowest rated club's mean in that league-season. Imputed rows are flagged.
   H1 is also reported on rated opponents only.
7. **Minutes.** Stat-sheet minutes where present, else minutes from lineups
   and substitution events. On UCL 2023/24 the event minutes match stat
   minutes at r = 0.994 (MAE 2.4 min).
8. **H5 threshold.** A UCL minimum of ≥270 minutes was declared at
   execution, not in the pre-registration.
9. **No 2026/27 hold-out.** The season is not available, so the planned
   out-of-sample confirmation was not run.
10. **M4** is v4 competence computed on VAEP. The rank-based variant (M4r)
    is reported alongside it.

## 6. Re-run: H2 and H5 on rank-based SKM-AQ

*Specified after the first run, so it is reported as its own family. It
does not replace the registered tests above.*

**Measure.** Each action's AQ is scored by its percentile among all study
actions of the same type by players in the same position. Percentiles are
pooled across competitions and seasons, so league and UCL games share one
scale, and centred at 0. A player-season's score is the mean centred
percentile shrunk towards 0 with an empirical-Bayes prior:
sum / (n + k). The prior strength k is estimated from the league seasons:
k ≈ 233 actions for AQ and 250 for the same construction on raw VAEP.
Code: `ranked_scores` in `src/skm/study/attackers.py`.

**Reliability is fixed.** Season-to-season ρ is 0.45 [0.37, 0.52], up from
0.16 for raw per-action AQ. That is level with rank-based competence (0.46)
and npG+A (0.44), though still below npxG+xA (0.58). For the 42 PL ↔ top-5
movers, pre/post agreement rises from ρ 0.00 to 0.33.

| | Registered (raw AQ) | Re-run (rank-based AQ) |
|---|---|---|
| H2: A − B, role-stratified | −0.0002 [−0.0011, +0.0009] | **+0.0095 [+0.0011, +0.0170]**, p = 0.028, Holm 0.056 |
| H2: same, adjusted for league dominance | — | +0.0061 [−0.0022, +0.0131], p = 0.13 |
| H5: within-player ρ domestic ↔ UCL, AQ | 0.20 [0.09, 0.29] | 0.52 [0.39, 0.61] |
| H5: same for npxG+xA | 0.57 [0.48, 0.63] | 0.57 [0.48, 0.63] |
| H5: ρ(AQ) − ρ(npxG+xA) | −0.37 [−0.45, −0.27] | −0.05 [−0.16, +0.06] |

### H5r: now as portable as output, not more

Rank-based AQ carries across competitions about as well as npxG+xA: 0.52
vs 0.57. The difference CI is centred near 0, so H5 is still not supported.
Its registered direction ("more stable than output") would need the CI to
sit above 0. This does not depend on the shrinkage: unshrunk 0.51, and
0.50 vs 0.54 after partialling out minutes in both competitions. At ≥1,500
minutes AQ edges ahead (0.58 vs 0.55), but the paired difference is not
significant.

### H2r: top-6 PL attackers rank higher, but it is mostly team dominance

On the ranked measure, cohort A (top-6 PL) attackers score *above*
cohort B (superclubs). That is the opposite of H2's prediction. B sits at
the 33rd within-season percentile against A's 50th. Before reading this as
"PL elite attackers execute better", two checks:

- **Ranked AQ falls with team strength in every league.** ρ with
  pre-season Elo is −0.18 to −0.31 by league. Within their own leagues, the
  four superclubs' attackers sit at the 34th percentile, the other top-4
  clubs in those leagues at the 42nd, and everyone else at the 53rd. A
  likely cause is something SKM-Lite cannot see: dominant teams' attackers
  play many final-third actions against packed defences. Those actions
  carry a high location-based expectation and return less. Without 360
  data the expectation model cannot price the low block.
- **The superclubs dominate their leagues far more.** Mean pre-season Elo
  above the league-season mean is +249 for B and +140 for A. Adjusting
  aq_rank for this dominance cuts the A − B gap by a third, to +0.006
  [−0.002, +0.013], and the CI then includes 0. The gap also halves at
  ≥1,500 minutes.

**The situation adjustment adds little once actions are ranked.**
Rank-based AQ and rank-based VAEP correlate at 0.98, and both at
0.96–0.98 with rank-based competence (M4r). Every H2r and H5r number for
ranked VAEP is within noise of ranked AQ. Ranking within position and
action type already absorbs most of what E[ΔP | situation] removes under
SKM-Lite. The ranked measures also do not track output: ρ with npG+A is
−0.07. They measure how well a player executes each type of action, not
how much value they create.

### Updated reading

- **H2.** Under comparable conditions there is no evidence that superclub
  attackers execute better than top-6 PL attackers. The raw measure was too
  noisy to tell. The reliable measure points the other way (A > B), but not
  significantly after Holm. Most of that edge goes once team dominance is
  accounted for. The defensible statement: **no detectable execution gap
  in either direction, once the superclubs' greater league dominance is
  allowed for.** Separating "better attackers" from "attackers playing
  against deeper blocks" needs 360 data.
- **H5.** Falsified as registered. With a reliable measure, context-adjusted
  execution ports across competitions *as well as* xG-based output, but
  not better.
- H1 and H3 are unaffected.

### 6b. Low-block proxies in the expectation model

**What was added.** §6 attributed part of the A − B gap to a penalty for
team dominance and suspected deep defensive blocks. To test that, the
expectation model E[VAEP | situation, opponent Elo] gained four event-only
proxies. Each is computed only from actions *before* the current one:

- the opponent's mean defensive-action height (tackles, interceptions,
  clearances, fouls; metres from its own goal) over the last 10 minutes
- the acting team's share of actions over the last 10 minutes
- the share of the acting team's actions that started in the final third,
  over the last 10 minutes
- the opponent's defensive-action height over its other games that season

Code: `block_features` in `src/skm/models/action_quality.py` (unit-tested)
and `lowblock_stage` in `src/skm/study/attackers.py`. The result is stored
as a separate column (`aq_lb`), so §2–§6 still reproduce.

**The proxy detects deep blocks.** Team dominance correlates with the
opponent defensive height an attacker faces at ρ = −0.48. Dominant teams'
attackers meet deeper defending.

**It doesn't change AQ.**

| | Ranked AQ (§6) | Ranked AQ + low-block proxies |
|---|---|---|
| Out-of-fold R² of the expectation model (per action) | 0.0129 | 0.0128 |
| ρ(team dominance, ranked AQ) | −0.22 | −0.21 |
| H2r A − B | +0.0095 [+0.0011, +0.0170] | +0.0093 [+0.0002, +0.0165], Holm 0.092 |
| H2r A − B, dominance-adjusted | +0.0061 [−0.0022, +0.0131] | +0.0061 [−0.0024, +0.0128] |
| H5r ρ domestic ↔ UCL (npxG+xA 0.57) | 0.52 | 0.51 |
| Season-to-season ρ | 0.45 | 0.46 |
| Movers' pre/post ρ | 0.33 | 0.34 |

**Why not.**

1. The location features already carry most of it. A deep block pushes
   the attacking team's actions into the final third, and the model
   already prices them by location.
2. Cohorts A and B face equally deep defending on this proxy: 34.5 m vs
   33.9 m, against 37.4–37.5 m for cohorts C and D. Block *depth* therefore
   cannot explain why B ranks below A.

The superclubs' remaining penalty must come from something an event-only
proxy doesn't see: how compact the block is, how many defenders are behind
the ball, or how the superclubs play (recycling possession rather than
forcing actions). Alternatively, VAEP may undervalue actions by teams whose
scoring probability is already high.

**Verdicts unchanged.** H2: no execution gap in either direction once
dominance is allowed for. H5: AQ ports about as well as xG-based output,
not better.

## 7. Next steps that would change the conclusions

- **A compactness term, not just depth.** §6b's event-only depth proxy
  detects deep blocks but leaves AQ unchanged. Separating execution from
  the dominance penalty needs 360 freeze frames: defenders behind the ball,
  and the space between the lines.
- **Lower-variance VAEP.** More training games or ensembling. The StatsBomb
  ceiling check showed model variance, not the data provider, limits
  agreement.
- **360 data** (SKM-Full) for the PL and one other league, to test whether
  the H1 difficulty gap grows once pressure is observed.
