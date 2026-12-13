# The Elite Attacker Paradox — empirical validation chapter (pre-registered design)

> **Status: executed (SKM-Lite, OpenPlay 2023/24–2025/26).** Results and
> deviations are in [`ELITE_ATTACKER_RESULTS.md`](ELITE_ATTACKER_RESULTS.md).
> This document is the design as pre-registered. Numbers here are design
> parameters, not data.

**Research question.** Does the Premier League's competitive strength
translate into superior *individual* attacking quality once opposition,
tactical system, opportunity quality and action difficulty are controlled?

**Public-facing framing.** *Does the best league in the world actually have
the best attackers?*

This is an empirical validation chapter for the existing SKM work. It is
not a new metric or a separate project. Its real purpose is to test whether
SKM-style contextual valuation **ports across competitive environments**
better than output metrics do. The league debate is the hook.

---

## 1. Hypotheses

The hypotheses are not mutually exclusive. Each one has a stated test and
a way it could fail.

| ID | Hypothesis | Test | Falsified if |
|---|---|---|---|
| H1 League difficulty | PL attackers face harder average attacking conditions | Compare the distribution of pre-action difficulty `D` and opponent strength across cohorts | PL `D` / opponent-strength distribution is not shifted upward (CI of median difference includes 0) |
| H2 Individual quality | Superclub attackers execute better *under comparable conditions* | `AQ` (§3) compared on matched situation strata | Matched `AQ` gap CI includes 0 |
| H3 System inflation | Dominant teams inflate conventional attacker stats via opportunity creation | Gap between M0/M1 rank and `AQ` rank, regressed on team strength | No positive association between team strength and (M0 rank − AQ rank) |
| H4 Ceiling vs depth | PL has more depth, superclubs a higher top tier | Compare top-5/10/20, P95 and median of `AQ` | Top-tier and median differences have the same sign |
| H5 Cross-competition consistency | Context-adjusted quality is more stable across domestic ↔ European play than output | Within-player domestic-vs-UCL correlation for `AQ` vs M0/M1 | `AQ` within-player correlation is not higher than M1's (bootstrap CI) |

## 2. Cohorts

These are defined by rules, not by picking famous players.

| Cohort | Definition |
|---|---|
| A — PL elite | Attackers at the six PL teams ranked highest by **pre-season** Club Elo (not by final table, which would leak the outcome) |
| B — European superclubs | Real Madrid, Barcelona, Bayern Munich, PSG |
| C — Rest of PL | All other PL attackers (depth baseline) |
| D — Rest of top-5 leagues | All other attackers in La Liga, Bundesliga, Serie A, Ligue 1 |

- **Roles:** striker, winger/inside forward, false nine, attacking
  midfielder. All comparisons are stratified by role, reusing
  `skm.models.weights.map_position_group`.
- **Eligibility:** ≥900 minutes per season in the role, so small-sample
  players don't drive the extremes.
- **Window:** 2023/24–2025/26. 2026/27 is a separate, held-out replication
  that is run once and not tuned.
- **Asymmetry to disclose:** cohort B has 4 clubs and cohort A has 6. Top-k
  comparisons in H4 must be made per club *and* per cohort, or the cohort
  sizes alone will drive the result.

## 3. How SKM enters

The current metric is **additive in the context terms**:

```
SKM_i = ΔP_i × (1 + 0.3·D_i + 0.3·C_i + 0.3·R_i)        (v1, src/skm/config.py)
competence = shrunk z(value | position_group, action_type)   (v4, src/skm/models/competence.py)
```

The double-counting concern (D, C and ΔP sharing information) still
applies. `ΔP` already conditions on location and game state, so `D` and
`C` can partly re-reward the same thing. The ablation in §6 tests this
directly.

### New measure: SKM-AQ (execution above expectation)

v4 conditions only on **(position, action type)**. SKM-AQ extends the
conditioning set to observable pre-action circumstances:

```
AQ_i = ΔP_i − E[ΔP_i | X_i]
X_i  = {action type, start location, pressure / D_360 where available,
        game state, opponent strength (pre-match Elo), role}
```

- `E[ΔP | X]` is fit **out-of-fold**. A player's own actions never train
  their own expectation, so `AQ` can't be absorbed into the baseline.
- **Separate choice from execution.** `AQ` evaluates execution *given* the
  chosen action. Decision quality needs a second model:
  `E[ΔP | X, chosen]` − `max_a E[ΔP | X, a]`, over feasible action types.
  This is reported separately and never blended into `AQ`.
- **Standardised environment.** Each player's expected `AQ` is reported on a
  common reference distribution of situations: the pooled role-specific
  distribution of `X`. This separates "good player" from "good situations".
- **Opportunity environment** is reported as its own number per player:
  the mean `E[ΔP | X]` of the situations they received. That number is the
  direct test of H3.

## 4. Experiments

### A — Conventional stats vs SKM (incremental validity)

| Model | Metric |
|---|---|
| M0 | npG + A /90 |
| M1 | xG + xA /90 |
| M2 | xT /90 (`skm.models.xthreat_value`) |
| M3 | VAEP /90 |
| M4 | SKM v1 / v4 competence /90 |
| M5 | SKM-AQ |

Report Spearman ρ between models, rank movement per cohort, and whether
M4/M5 carry information beyond M3. VAEP is the baseline that matters, since
it already measures ΔP. The existing pre-registered target ρ(SKM, ΔP) < 0.99
carries over.

### B — Champions League as a common environment (centrepiece)

Within-player comparison of domestic vs UCL `AQ`, controlling for pre-match
opponent Elo and stage. Two caveats must be modelled, not just noted:

1. **Opponents differ by cohort.** PL elite and superclubs draw different
   UCL opponents, so UCL is only *more* comparable, not standardised.
   Opponent Elo goes into `X`.
2. **Selection.** Only qualifying clubs appear, and knockout minutes are
   conditional on progressing. Analyse group/league-phase matches
   separately from knockouts.

### C — Difficulty vs execution

This is a 2-D profile per player: mean `D` (how hard their situations were)
against `AQ` (how well they executed). It tests H1 and H2 without assuming
that "the PL is harder" or applying a league multiplier.

### D — Cross-league transfers (portability)

Players who moved between the PL and another top-5 league act as partial
self-controls. Compare pre/post-move stability of M0/M1 vs `AQ`, controlling
for age, role change, minutes and team strength.

- **In-window movers** (usable with 2023/24+ data): Kane (Tottenham →
  Bayern, 2023), Olise (Crystal Palace → Bayern, 2024), Luis Díaz
  (Liverpool → Bayern, 2025).
- **Out-of-window movers** need earlier seasons: Haaland (2022), Raphinha
  (2022), Sancho (2021). Either extend the window back for Experiment D only
  or drop them. Don't mix windows silently.
- **n is small.** Three to six named players can't support inference alone.
  The real cohort is *all* PL ↔ top-5 movers with ≥900 minutes on both sides,
  benchmarked against a hierarchical Bayesian league-translation model.
  Named players are illustrations, not the sample.

**Success criterion:** `AQ` predicts post-move per-90 performance with lower
error than M1 and M3 on a chronological split.

### E — Ceiling vs depth

Compare top-5/10/20, P95, median and a concentration index (share of elite
`AQ` held by the top 4 clubs) between PL and non-PL populations, with
clustered bootstrap CIs (players clustered within clubs). Both sides of the
debate can be right: depth and ceiling are different properties of a
distribution.

## 5. Data — what exists today vs what the study needs

**The current repo sample can't run the main study.** It is 216 StatsBomb
open-data matches (see [RESULTS.md](RESULTS.md)), and every club slice is a
single team:

| Slice | Matches | Coverage |
|---|---|---|
| 1. Bundesliga 2023/24 | 34 | Bayer Leverkusen only |
| La Liga 2020/21 | 35 | Barcelona only |
| Ligue 1 2022/23 | 32 | PSG only |
| World Cup 2022 | 64 | All matches |
| Euro 2024 | 51 | All matches |

There are no PL matches, no UCL matches, and the only 2023/24+ club data is
Leverkusen. Cohorts A, C and D and Experiments B and D all need a new
source.

| Candidate source | Use | Status |
|---|---|---|
| StatsBomb open data (+360) | SKM-Full: difficulty / geometry validation | In use. 360 lifts the difficulty AUC from 0.69 to 0.83 |
| OpenPlay (`nlbair/openplay`) | SKM-Lite: broad cross-league + UCL event coverage | **Not yet audited.** Coverage, provenance, licence and event quality must be verified before any use. Reported figures (~26.5k matches incl. UCL, 2014/15–2025/26) are unconfirmed |
| Understat | M0/M1 baselines for top-5 leagues | Not integrated |
| Club Elo | Pre-season cohort definition; pre-match opponent strength | Not integrated. Replaces the in-competition goal-difference proxy in `match_context.py`, which can't be used across leagues |
| socceraction | VAEP / xT baselines | In use |

**Two tiers, kept separate.**

- **SKM-Lite** uses events only: no `D_360`, and pressure comes from the
  event flag. All cross-league results are reported at this tier.
- **SKM-Full** adds 360 geometry. It is used only to check how much SKM-Lite
  `AQ` diverges where both are available, and the size of that divergence is
  reported.

## 6. What counts as validation

A ranking that looks intuitively right doesn't count as validation.

| Test | Evidence of success |
|---|---|
| Cross-league portability | Lower post-transfer prediction error than M1/M3 (Exp. D) |
| Temporal stability | Higher season-to-season split-half reliability than M1/M3 |
| Incremental validity | Out-of-sample gain over xG+xA, xT, VAEP |
| Context robustness | Lower sensitivity to opportunity environment, *without* zeroing genuine impact (checked by AQ still correlating with team results conditional on chances) |
| Expert agreement | Agreement with blinded analyst pairwise judgements (reuse the `skm.models.preference` Bradley-Terry scaffold) |
| Sensitivity | Conclusions hold across the D/C/R weight grid (0.0–0.5) and the shrinkage K grid |

**Methods:**

- Chronological train/test splits.
- Mixed models with player and team random effects.
- Clustered (player-within-club) bootstrap CIs.
- **Component ablation.** Drop D, C and R one at a time and measure the
  change in each H-test. If removing `D` leaves the results unchanged,
  `ΔP` already carries it, which is the double-counting test.
- **Multiple comparisons.** Five hypotheses across several metrics and
  roles. Pre-declare H2 and H5 as primary and treat the rest as
  exploratory with Holm correction.

## 7. Novelty

Context-adjusted, position-specific player indices on top-5-league data
already exist in the literature, with modest predictive gains, so
normalisation alone isn't the contribution. (A recent Sage-published Player
Stat Index study has been referenced for this point. Verify the citation
before it goes into [RELATED_WORK.md](RELATED_WORK.md).)

The defensible contribution is narrower:

> Difficulty-adjusted, event-level attacking valuation that separates
> realised contribution from execution above situational expectation, and
> is tested for portability across competitive environments.

## 8. Execution plan

| Phase | Deliverable | Runs on current data? |
|---|---|---|
| 0. Pilot (below) | National-team common-environment check | **Yes** |
| 1. Data audit | OpenPlay coverage / quality / licence report, schema map to SPADL | Needs download |
| 2. Baselines | M0–M3 cross-league rankings | Needs Phase 1 |
| 3. SKM-AQ | Out-of-fold `E[ΔP | X]`, AQ + decision split | Prototype on current data; full run after Phase 1 |
| 4. UCL validation | Exp. B | Needs Phase 1 |
| 5. Transfer validation | Exp. D | Needs Phase 1 |
| 6. Stats | H-tests, ablation, sensitivity | — |
| 7. Write-up | Technical report + public article + notebook | — |

### Phase 0 pilot: international tournaments as a common environment

This is the one version of Experiment B the repo can run **now**. World
Cup 2022 and Euro 2024 are fully covered (115 matches). In those
tournaments, PL-based and superclub-based attackers play in *the same
competition, for national teams*, which removes club system and club
opportunity creation.

- **Needs:** a reviewer-filled `data/external/player_club_at_tournament.csv`
  (`player_id, tournament, club, league`). It ships empty and is never
  inferred or fabricated, the same pattern as `human_match_context.csv`.
- **Test:** compare `AQ` (and M0/M1) for cohort A vs cohort B attackers within
  tournaments, controlling for national-team strength (pre-tournament Elo).
- **Limits:** small n, short tournaments, national-team role ≠ club role.
  This is a feasibility check for the `AQ` pipeline and the H2 comparison,
  not a verdict on the debate.

## Applications

The same machinery applies to recruitment, transfer valuation (Exp. D is
the TransferSignal question) and tactical fit.
