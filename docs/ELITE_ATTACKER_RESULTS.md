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
| **H2** Superclub attackers execute better under comparable conditions (primary) | A − B mean SKM-AQ per action −0.0002 [−0.0011, +0.0009], Holm p = 1.0. Per 90: −0.035 [−0.072, +0.003] | **Not supported.** No detectable A–B gap in execution. |
| **H5** AQ more stable domestic ↔ UCL than output (primary) | Within-player ρ: AQ/90 0.20 [0.09, 0.29], xG+xA/90 0.57 [0.48, 0.63]. Difference −0.37 [−0.45, −0.27] | **Falsified.** AQ is *less* portable than xG+xA. |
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

## 6. Next steps that would change the conclusions

- **A more reliable AQ.** Pool AQ across seasons with player-level shrinkage,
  or rank it within action type, as M4r does for competence. Phase 2 found
  that ranking lifts within-position reliability from 0.11 to 0.41. H2 and
  H5 should be re-run on that version before the nulls are interpreted.
- **Lower-variance VAEP.** More training games or ensembling. The StatsBomb
  ceiling check showed model variance, not the data provider, limits
  agreement.
- **360 data** (SKM-Full) for the PL and one other league, to test whether
  the H1 difficulty gap grows once pressure is observed.
