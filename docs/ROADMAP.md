# Roadmap

SKM's public number will keep evolving from an **action-level** proxy
toward a **moment-based**, position-fair `skm_per90`. This page is the
high-level vision; see [RESULTS.md](RESULTS.md) for what's validated so far.

## Vision

Football is a sequence of moments — short episodes where pressure,
scoreline, and team objectives shift. Players should be credited for
**involvement in successful moments**, not only for touching the ball.

```
StatsBomb events → moment segmentation → chance + control value
                 → player credit shares → position-normalized SKM
```

## Where things stand

v1–v3 are the **value-construction pipeline**; **v4 competence is the
headline metric** that finally delivers the founding thesis (position
competence, not attacking intent), and **v5 layers decisive-action and
pressure context on top of it**.

| Layer | Role | What it does |
|---|---|---|
| **v1 — SKM-Chance** | value pipeline | Action-level: VAEP ΔP weighted by difficulty, context, role |
| **v1.5 — Adjusted SKM** | value pipeline | + position, role, game-state, and sequence weights |
| **Moments / v2 credits** | value pipeline | Segment matches; roll value up per moment; share across involved players |
| **v3 — Position-normalized** | value pipeline | Players compared to positional peers, not the whole league |
| **360 geometry** | value pipeline | Real defender positions (StatsBomb 360) refit the difficulty model |
| **v4 — Competence (BASE)** | **headline** | Each action scored vs positional-peer expectation for that type. Decoupled from goals+assists (ρ≈+0.03); surfaces Kanté (18th) and other ball-winners with zero output |
| **v5 — Contextual layers** | **on v4** | Context-weighted decisive actions (goals/assists/saves/line-breaks/tackles — low-xG & comeback/late/result-swinging weighted up) + a press-breaking component |

Full validation numbers: [RESULTS.md](RESULTS.md).

## v5 — what's built now, and what's honestly approximate

Built on event data (`skm.models.contextual`, `skm-build-v5`):
- **Difficulty-weighted decisive actions**: a low-xG goal outweighs a
  high-xG tap-in; a save scales with the shot xG faced. A validated example:
  a low-xG late comeback winner scores **6×** a high-xG blowout tap-in.
- **Game-state leverage**: comeback / final-minutes / result-swinging
  actions weighted up, garbage time down.
- **Press-breaking**: successful retention/progression under pressure,
  scaled by 360 defender distance.
- **Match importance** (`skm.models.match_context`, `--match-context`):
  opponent strength (each team's in-competition goal-difference z-score, so
  facing a stronger side is weighted up) × competition stage (Group → R16 →
  QF → SF → **Final**; the WC final scores ~1.66× a group game). Fixes the
  stub `opponent_quality` (was constant 1.0).

Result on the 216-match sample: ρ(v5, goals) ≈ **−0.01** (decisive actions
rewarded heavily but *within context*, not by raw output); top-40 spans
every position with centre-backs leading.

**Honestly approximate (hand-set or proxied, disclosed):** the blend weights
are hand-set, not fitted; "led to the win" is a proxy (acted while not
ahead, late, team won), not true causal attribution.

**Fixed: decisive-action linking.** xG and assist flags used to be joined on
(match, player, whole minute) because the flattened events dropped the
StatsBomb event id. On the 34 Bundesliga 23/24 matches that produced
**199 assist flags for 85 real assists** (114 on the wrong action: same-minute
passes, dribbles, and one shot), and **0 of 231 keeper saves** received the
xG of the shot faced, so save difficulty silently defaulted. Events now keep
`event_id`, `pass_assisted_shot_id`, `shot_key_pass_id` and `faced_shot_xg`,
and v5 joins on SPADL `original_event_id`: 85/85 assists and 231/231 saves
link exactly. Rebuilt 2026-12-12; on its own the fix barely moves v5 (rank ρ 0.999, same
top 40).

## v6 — from player valuation to football intelligence (proposed)

The aim is a football ontology: explicit entities (competition → match →
match state → team → formation → role ← player; moment → action / off-ball /
pressure / spatial configuration → effect → consequence → valuation →
calibration) so SKM can say *why* an action mattered, not only how much.

| Layer | What SKM should understand | Maturity in this repo |
|---|---|---|
| Event | Pass, tackle, interception, shot | Implemented |
| Identity / relations | `PASS → ASSISTED → SHOT`, `SAVE → FACED → SHOT`, `ACTION → BELONGS_TO → MOMENT` | **Started** — event ids + assist/key-pass/faced-shot links (above); moment membership exists in `moments.py` |
| Spatial | Positioning, lanes, space | Partial — 360 defender geometry at event time only |
| Temporal | Timing, sequence, transitions | Partial — moments, sequence weights |
| Tactical | Formation, role, team shape | Partial — position groups, role clusters; no formation/shape |
| Situational | Scoreline, importance, pressure | Partial — game state, opponent strength × stage, pressure |
| Relational | Teammates, opponents, partnerships | Early |
| Historical | Form, comparable situations | Partial — season-level competence only |
| Behavioural | Decision tendencies, risk appetite | Proposed |
| Physical | Fatigue, workload | Proposed — not derivable from event data; stays "unknown" rather than inferred |
| Counterfactual | Available alternatives and their value | Proposed — needs tracking or 360 for option sets |
| Learning | Updating from expert feedback | Scaffolded — `preference.py` Bradley-Terry, no real labels yet |

**Phases:**

1. **Event identity and relationships** (started). Keep ids end-to-end and
   materialise edges as a table (`src, relation, dst`) rather than a graph
   database. Next edges: `ACTION → PRECEDES → ACTION`, `PLAYER → OCCUPIES →
   ROLE` per match, `MOMENT → OCCURS_DURING → MATCH_STATE`.
2. **Pre-action context** — a per-action snapshot (minute, score, role,
   importance, nearby defenders from 360, historical competence). Fields
   that can't be observed (fatigue, instructions) are stored as missing,
   never imputed. *Status (2026-12):* `skm.models.action_quality` builds the
   context and fits out-of-fold E[ΔP | context]. The resulting SKM-AQ is
   **not more reliable** than rank-based competence (0.41 vs 0.41 within
   position; [RESULTS.md](RESULTS.md#v6-phase-2-skm-aq-situational-expectation-a-negative-result)).
   Next: validate against PFF FC grades ([PFF_WC2022.md](PFF_WC2022.md)) and
   train on OpenPlay's larger samples ([OPENPLAY_AUDIT.md](OPENPLAY_AUDIT.md)).
3. **Decision quality** — split each action into decision, execution,
   difficulty and realised impact. Execution reuses SKM-AQ from
   [ELITE_ATTACKER_STUDY.md](ELITE_ATTACKER_STUDY.md); decision needs the
   value of alternatives, which event data can only approximate (option sets
   from 360 freeze frames; tracking for anything stronger).
4. **Learning from evidence** — extend the existing "Label moments" tab to
   paired-moment questions (better decision? harder execution? more value?
   which context mattered? what's missing?) and calibrate on held-out
   matches with the Bradley-Terry model.

## The end goal — a live-video organic pipeline (future, honestly scoped)

The truthful version of SKM breaks **frames / live video into SKM-specific
"moment frames"** and generates every data point *organically* from the
video, rather than approximating context from event feeds. A CV pilot
(detection + tracking + pitch homography on user-owned clips) is stage 1 of
this and is **not** production-ready — broadcast pans break single-frame
calibration and ball detection is weak — so it is developed on a separate
experimental branch rather than shipped here. Anything that can't be
done cleanly on event data (true causal chains, continuous pressure
geometry, off-ball chance creation) is scoped **here**, not faked in the
current metric.

**Human-reviewed context — already wired.** Signals automation can't derive —
player-vs-player matchup quality (beating a specific elite fullback; 360 has
no player identities) and real-world stakes (title / qualification /
relegation) — are an optional reviewer-set per-game multiplier
(`data/external/human_match_context.csv`, ships empty; absent → neutral 1.0,
never fabricated). This is the honest home for them in the end-goal pipeline:
a human supplies what the data can't, the same pattern as the expert
moment-preference labels — not automated guesses.

## Also next

- **Cross-league validation chapter** — [ELITE_ATTACKER_STUDY.md](ELITE_ATTACKER_STUDY.md):
  pre-registered design, **executed** on OpenPlay 2023/24–2025/26 (SKM-Lite);
  see [ELITE_ATTACKER_RESULTS.md](ELITE_ATTACKER_RESULTS.md). H1 and H3 are
  supported, H2 is null, H5 is falsified (also on a rank-based AQ). Event-only low-block
  proxies don't remove the team-dominance penalty; that needs 360 data.
- **Expert calibration** (pairwise moment preferences) — scaffolded, needs
  real labels.
- **Fitted blend weights** for v5 once a validation target (expert labels or
  a scout study) exists — today's weights are deliberate priors.

## Related documents

- [RESULTS.md](RESULTS.md) — validated findings and headline numbers
- [SKM_MARKET_POSITIONING.md](SKM_MARKET_POSITIONING.md) — what SKM can and can't claim
- [CASE_STUDIES.md](CASE_STUDIES.md) — example players
- [RELATED_WORK.md](RELATED_WORK.md) — VAEP, xT, and related frameworks
- [WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) — one real action, fully decomposed
