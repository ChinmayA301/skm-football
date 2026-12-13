# SKM — Skill-Key Moments

[![CI](https://github.com/ChinmayA301/skm-football/actions/workflows/ci.yml/badge.svg)](https://github.com/ChinmayA301/skm-football/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://skm-football.streamlit.app/)

![Position mix of each metric's top 40: competence puts 6 centre-backs in the top 40, VAEP 5, goals+assists none](docs/assets/metric_position_balance.png)

<sub>Rank by output and no centre-back makes the top 40; by VAEP, five; by competence,
six. Full numbers and caveats in [docs/RESULTS.md](docs/RESULTS.md).</sub>

### ▶ [Try the live dashboard](https://skm-football.streamlit.app/)

An open, reproducible pipeline for **process-based player valuation** in
football — built to answer a specific complaint: goals and assists reward
the final touch, but football is a chain-reaction sport, and most of what
decides matches happens before the ball reaches the box.

The headline metric is **competence (v4)**: every action scored against what
a *positional peer* does with that action type, so it measures
**position-specific competence, not attacking intent**. On 216 open-data
matches it is largely decoupled from output — ρ(competence, goals+assists) =
**+0.03** — and surfaces ball-winners and defenders outcome metrics miss
(Kanté ranks 18th of 233 with *zero* goals or assists). **v5** layers
context-weighted decisive actions (a low-xG comeback winner ≫ a high-xG
tap-in), press-breaking, and match importance (opponent strength ×
competition stage) on top.

Underneath, the **value pipeline** (v1–v3) scores every on-ball action by its
downstream effect on scoring probability (VAEP), adjusts for difficulty,
game-state, and role, rolls actions into match **moments**, and normalizes
players within position — feeding the competence base above.

```
SKM_i    = ΔP_i × (1 + 0.3·D_i + 0.3·C_i + 0.3·R_i)
AdjSKM_i = SKM_i × position_w × role_w × game_state_w × sequence_w
```

**Sample:** StatsBomb open data, 216 matches across 5 competitions
(Bundesliga 2023/24 · World Cup 2022 · Euro 2024 · Ligue 1 2022/23 ·
La Liga 2020/21) · 487,496 scored actions · 233 players with ≥400 actions.

**What's validated:** two pre-registered targets — SKM shouldn't be a VAEP
clone (ρ < 0.99) and shouldn't punish progressive midfield work (ρ > 0) —
both pass under the position-normalized ranking. Real defender-position
data (StatsBomb 360) lifts the difficulty model's held-out accuracy from
0.69 to 0.83 AUC. Full numbers: [docs/RESULTS.md](docs/RESULTS.md).

Data: [StatsBomb open data](https://github.com/statsbomb/open-data) ·
Models: [socceraction](https://github.com/ML-KULeuven/socceraction) (VAEP, SPADL, xT)

---

## How it works

```mermaid
flowchart LR
  StatsBomb[StatsBomb open data]
  Events[events.parquet]
  VAEP[VAEP ΔP + D/C/R]
  Moments[moment segmentation]
  Credits[moment credits — v2]
  V3[position-normalized — v3]
  StatsBomb --> Events --> VAEP --> Moments --> Credits --> V3
```

| Stage | Command | Output |
|---|---|---|
| Ingest + features | `skm-build-events` | `events.parquet` |
| VAEP + SKM (v1 / v1.5) | `skm-build-scores` | `actions_scored.parquet`, `player_leaderboard.parquet` |
| Moment segmentation | `skm-build-moments` | `moments.parquet`, `moment_players.parquet` |
| Moment credits (v2) | `skm-build-credits` | `player_credits.parquet`, `player_skm_v2.parquet` |
| Real defender geometry (360) | `skm-build-360` | `D_360`, `skm_360` |
| Position-normalized (v3) | `skm-build-phase6` | `player_skm_v3.parquet` |
| **Competence (v4 — headline)** | `skm-build-competence` | `player_competence.parquet` |
| **Contextual (v5)** | `skm-build-v5 [--match-context]` | `player_skm_v5.parquet` |
| Validation | `skm-validate` | `data/reports/` (generated locally) |
| Match replay | `skm-export-replay --game-id <id>` | Self-contained HTML with live SKM overlays |
| Dashboard | `streamlit run app/streamlit_app.py` | Interactive explorer |

---

## Quickstart

```bash
git clone https://github.com/ChinmayA301/skm-football.git
cd skm-football
chmod +x scripts/setup_venv.sh
./scripts/setup_venv.sh
source .venv/bin/activate

skm-build-events --max-matches 3
skm-build-scores --max-games 5
skm-validate
streamlit run app/streamlit_app.py
```

Full multi-competition sample (216 matches, ~15 min):

```bash
skm-build-events --competitions "1. Bundesliga:2023/2024,FIFA World Cup:2022,UEFA Euro:2024,Ligue 1:2022/2023,La Liga:2020/2021"
skm-build-scores --competitions "1. Bundesliga:2023/2024,FIFA World Cup:2022,UEFA Euro:2024,Ligue 1:2022/2023,La Liga:2020/2021"
skm-build-moments && skm-build-credits && skm-build-phase6
skm-build-competence && skm-build-v5   # v4 headline + v5 context layers
skm-validate && skm-export-reports
```

---

## The dashboard

[![SKM dashboard — the competence tab, ranking players against positional peers](docs/assets/dashboard_competence.png)](https://skm-football.streamlit.app/)

Live at **[skm-football.streamlit.app](https://skm-football.streamlit.app/)**, or run it
locally with `streamlit run app/streamlit_app.py`. Eight tabs:

| Tab | What it shows |
|---|---|
| ⭐ Competence (v4/v5) | The headline metric — players scored against positional peers, with the top-40 position balance |
| Leaderboard | Sortable SKM / adjusted SKM / ΔP / xT per-90 rankings |
| Match timeline | Cumulative SKM by team across a single match |
| Player profile | Per-player D/C/R component breakdown (radar chart) |
| Hidden influence | Players ranked much higher by SKM than by xT or goals |
| Validation | Tier 1–3 correlations against ΔP, xT, outcomes, and public ratings |
| Moments | Moment map per match, top moments, v1-vs-v2 rank movers |
| Label moments | Collects pairwise "which moment mattered more" judgments for the expert-preference calibration in [docs/ROADMAP.md](docs/ROADMAP.md) |

The hosted copy runs on Streamlit's free tier, which sleeps after 12 hours without
visitors — if you land on a *"this app has gone to sleep"* page, click **"Yes, get this
app back up!"**; anyone can wake it and it takes under a minute. To deploy your own copy,
see [docs/DEPLOY.md](docs/DEPLOY.md).

## Match replay

`skm-export-replay --game-id <id>` renders a self-contained HTML page
that replays a real match's event stream on a 2D pitch — moments flagged
as they happen, cumulative team SKM bars, a live top-player ticker — with
an optional mode to overlay the same flags on a local video clip you own,
synced to the match clock. No broadcast footage is bundled or fetched.

---

## Validation

```bash
skm-export-reports
skm-validate
```

- **Tier 1:** SKM vs ΔP, xT
- **Tier 2:** vs goals, assists, xG, progressive actions
- **Tier 3:** vs FotMob ratings in [`data/external/bundesliga_2324_benchmarks.csv`](data/external/bundesliga_2324_benchmarks.csv) (Bundesliga slice only)

Reports write to `data/reports/` (not committed; regenerate after building scores). Full headline results: **[docs/RESULTS.md](docs/RESULTS.md)**.

---

## Known limits

| Limit | Why it's there |
|---|---|
| ρ(v3, progressive/90) is barely positive (+0.07) | The position-normalization fix works, but the effect is modest — next lever is moment-type weighting, not more tuning |
| Competence ranks are noisy for individual players | Split-half reliability is ~0.29 (score half a player's matches, predict the other half); a player-level shrinkage tuned on held-out data keeps thin samples off the top, but ranks a few places apart aren't meaningful |
| 216-match sample mixes club and tournament contexts | Not full seasons; FotMob benchmark coverage is Bundesliga-only |
| Off-ball involvement not credited | StatsBomb 360 samples positions at event time only, not continuously |
| Position/weight priors are hand-set, not fitted | Disclosed and clipped to modest ranges (see [docs/RESULTS.md](docs/RESULTS.md)) |

---

## Documentation

| Document | Description |
|---|---|
| [docs/RESULTS.md](docs/RESULTS.md) | Validated findings and headline numbers |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Vision and what's next |
| [docs/SKM_MARKET_POSITIONING.md](docs/SKM_MARKET_POSITIONING.md) | What SKM can and cannot claim vs. market stats |
| [docs/CASE_STUDIES.md](docs/CASE_STUDIES.md) | Example players (validation narratives) |
| [docs/RELATED_WORK.md](docs/RELATED_WORK.md) | VAEP, xT, and related frameworks |
| [docs/ELITE_ATTACKER_STUDY.md](docs/ELITE_ATTACKER_STUDY.md) | Pre-registered validation chapter: cross-league attacking quality |
| [docs/ELITE_ATTACKER_RESULTS.md](docs/ELITE_ATTACKER_RESULTS.md) | Its results on OpenPlay 2023/24–2025/26: H1 and H3 supported, H2 null, H5 falsified |
| [docs/WORKED_EXAMPLE.md](docs/WORKED_EXAMPLE.md) | One real action, fully decomposed |
| [docs/DEPLOY.md](docs/DEPLOY.md) | Streamlit Cloud deployment |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, tests, and contribution guide |

---

## Requirements

- Python 3.9+
- `numpy>=1.26,<2.0` (required by socceraction)
- VAEP uses sklearn `GradientBoostingClassifier` by default (no XGBoost/OpenMP required)

See [CONTRIBUTING.md](CONTRIBUTING.md) for install troubleshooting.

---

## Data attribution

This project uses [StatsBomb open data](https://github.com/statsbomb/open-data). Credit StatsBomb in any publication or derivative work.

## License

MIT — see [LICENSE](LICENSE).
