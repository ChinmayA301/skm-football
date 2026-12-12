# OpenPlay audit

*Audited 2026-12-12. Code: `src/skm/data/openplay.py`, `scripts/openplay_crosscheck.py`.*

The cross-league study (`ELITE_ATTACKER_STUDY.md`) needs the top-5 leagues and
the Champions League. StatsBomb open data covers neither at scale. OpenPlay
does, so this audit asks two questions:

1. Can we use it?
2. If we can, does it measure the same football as StatsBomb?

**Verdict:** OpenPlay is usable for research inside this repo, but not for
publishing player-level results. Event counts and scores agree with StatsBomb.
Attacking value agrees well at team level and moderately at player level.
That is as well as StatsBomb VAEP agrees with *itself* when retrained on a
different set of games, so the provider is not the limiting factor; VAEP
model variance is. Defensive VAEP agrees neither across providers nor within
one. Player claims built on OpenPlay need to be replicated on StatsBomb
wherever the two overlap.

## 1. Provenance and licence

| | Finding |
|---|---|
| Distribution | GitHub release `archive-pg-1` of `PrinceGOdsplan/football-results-elo-events` (dated 2026-11-19), with a published `SHA256SUMS`. Every file is verified on download. |
| Stated licence | CC BY 4.0, crediting "openplay (Noah Bair)", data-v0.1.0. |
| Upstream | The upstream `openplay` repository could not be found or verified. |
| Schema | Opta event names, Opta 0–100 coordinates, WhoScored-style match ids (e.g. 899244). The data looks like scraped Opta/WhoScored feeds. |

**Risk.** If the events are scraped Opta data, a CC BY label from a third
party does not grant rights the redistributor never had. Handling rules
until the provenance is verified:

* Files are downloaded on demand into gitignored `data/raw/openplay` and are
  never committed.
* Derived per-player numbers are not published (no app bundle, no docs
  tables). Aggregate method results, like the agreement statistics below,
  are fine to report.

## 2. Coverage and content

* **Coverage:** 125 event files covering:
  * England, Spain, Italy, Germany and France, 2014/15–2025/26
  * UCL, UEL and the Super Cup over the same seasons
  * WC 2018 / 2022 / 2026, Euro 2016 / 2020 / 2024, Copa América, AFCON, the Club World Cup, Nations League A/B
* **Event density:** about 1,635 events per match, against about 3,500 for
  StatsBomb. There are no carries and no pressure events.
* **xG:** no column. The shot table gives the goal-mouth y position, body part
  and play pattern.
* **Qualifiers:** dropped. League files have no pass qualifiers at all (95% of
  `body_part` is empty), and international files keep only body part and play
  pattern. Crosses, corners, throw-ins, goal kicks and free kicks therefore
  arrive as plain passes (see §3).
* **Fixture table:**
  * 431 rows have no home team.
  * 8 of the 64 WC 2022 matches have no fixture row at all.
  * The formation table's home/away `side` fills every gap and agrees with the fixture table on all 25,100 matches both cover.

## 3. Converting to SPADL

`convert()` maps OpenPlay's event names to Opta's and runs socceraction's Opta
converter. Three fixes were needed to make the result comparable with
StatsBomb SPADL. Each one is tested in `tests/test_openplay.py`.

| Problem | Effect before the fix | Fix |
|---|---|---|
| Missing home team | The converter crashed (NaN → int) | Home team taken from fixture, then formation `side`, then the first event's team |
| Opta records outfield blocks as `Save` | 12.2 keeper saves per game vs StatsBomb's 5.6 (423 of 714 WC 2022 saves were by outfielders) | Saves by players not listed at GK are dropped; StatsBomb's converter drops blocks too |
| No pass qualifiers | No set pieces or crosses at all | Rebuilt from pass geometry (`infer_pass_qualifiers`), giving 8.9 corners, 41 throw-ins, 12.9 goal kicks and 19.6 crosses per game vs StatsBomb's 9.1 / 36.9 / 15.2 / 21.5. Free kicks can't be recovered. |

**Sanity checks on WC 2022:**
* All 64 matches convert, giving 110k actions.
* Goals: 170 plus 2 own goals, which matches the tournament's official total of 172.
* Away actions are flipped correctly: mean shot start_x is 89.7 for home teams and 15.5 for away teams.

## 4. Agreement with StatsBomb (WC 2022 + Euro 2024)

### Raw events

Matched on team pairs, 101 of the 102 matched matches have identical scores.
The exception is WC 2022's third-place match, which is missing its goal events
in OpenPlay. Team-game counts correlate strongly: shots 0.97 / 0.98 and passes
0.99 / 1.00 for WC / Euro.

### VAEP across providers

A VAEP model trained on OpenPlay SPADL is compared with StatsBomb VAEP.
Players are matched without names, since OpenPlay has none, by Hungarian
assignment on per-game footprints (action count, mean location, first and
last action time) plus a majority vote across games. Median vote purity is
1.00.

| | Before converter fixes | After fixes, pipeline StatsBomb model | After fixes, StatsBomb retrained on the same games |
|---|---|---|---|
| Matches matched | 103 / 115 | 103 / 115 | 103 / 115 |
| Team-game VAEP (Pearson) | 0.74 | 0.74 | 0.79 |
| Team-game offensive (Pearson) | 0.85 | **0.89** | 0.87 |
| Team-game defensive (Pearson) | 0.31 | 0.19 | 0.11 |
| Total VAEP, all team-games | 351 vs 294 | 288 vs 294 | 305 vs 365 |
| Players (≥150 actions in both) | 414 | 412 | 412 |
| Player tournament VAEP (Spearman) | 0.63 | 0.62 | 0.50 |
| Player VAEP per 100 actions (Spearman) | 0.53 | 0.57 | 0.40 |
| Top-25 overlap | 14 | 15 | 15 |

### Reading the table

* **Model variance, not provider, sets the ceiling.** Baseline: StatsBomb
  VAEP trained on the 115 tournament games against the pipeline's StatsBomb
  VAEP (216 games), scored on identical StatsBomb actions:

  | StatsBomb vs StatsBomb | |
  |---|---|
  | Action-level ΔP (Spearman) | 0.83 |
  | Team-game VAEP / offensive / defensive (Pearson) | 0.82 / 0.92 / **0.09** |
  | Player tournament VAEP, 531 players (Spearman) | 0.63 |
  | Player VAEP per 100 actions (Spearman) | 0.59 |

  OpenPlay vs the pipeline's StatsBomb model (0.62 / 0.57) is as close as
  StatsBomb is to itself. Retraining StatsBomb on the smaller game set drops
  agreement with OpenPlay to 0.50, which is consistent with noise from the
  smaller training set. Practical consequences:
  * train VAEP on many more games (OpenPlay's league seasons make that
    possible), or average over several fits
  * don't rank individuals on tournament-length VAEP

* **Attacking value transfers.** Team offensive VAEP agrees at about 0.89,
  and the fixes brought the overall VAEP level into line (288 vs 294).
* **Defensive value does not transfer** (r ≈ 0.1–0.3), even at team level,
  and it is just as unstable between two StatsBomb fits (r 0.09). VAEP's
  defensive component isn't a reliable signal at this sample size, whatever
  the provider. SKM-v5 credits defensive actions, so a defensive conclusion
  drawn from VAEP-defensive alone is not trustworthy.
* **Player rankings agree moderately** (ρ ≈ 0.6), and the gaps are
  systematic:
  * Full-backs and carriers rank lower on OpenPlay (Molina, Raum, N. Williams).
    OpenPlay has no carries; socceraction fills the gaps between events with
    synthetic dribbles, which carry less value.
  * Some centre-backs and goalkeepers rank higher on OpenPlay (Romero,
    N'Koulou, Mendy).

### Consequence for the study

* Run H1–H5 on attacking value (shots, passes into the final third, offensive
  VAEP).
* Report the StatsBomb replication for WC 2022 / Euro 2024 next to every
  OpenPlay result.
* Use no defensive or competence claim from OpenPlay alone.
