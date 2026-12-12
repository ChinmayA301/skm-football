# PFF FC World Cup 2022 data: assessment

*Checked 2026-12-12 from the shared Google Drive folder "FIFA World Cup 2022",
owned by gradientsports.archive@pff.com and shared by link.*

## What is there

| Folder | Content |
|---|---|
| Event Data | 64 match files, `<gameId>.json`, 14–26 MB each (~1.1 GB), plus *PFF FC Event Data Specification v2.5* (June 2025) |
| Tracking Data | 64 files, `<gameId>.jsonl.bz2`, 40–67 MB each (~2.8 GB), plus *Tracking Data Specification v2.2* |
| Metadata | One JSON per match: teams, kits, date, stadium and pitch size, `homeTeamStartLeft`, fps 29.97 |
| Rosters | Per-match rosters |
| Root | `competitions.csv`, `players.csv`, *PFF FC Change Log* |

Game ids run 3812–3859 and 10502–10517 (10517 is the final, Argentina–France).
The change log describes:
* a `sequence` column
* initial-touch events
* `stadiumMetadata` (pitch size, attacking direction)
* `positionGroupType`
* `playerId` keys shared between events and tracking

## Why it matters for SKM

Three things in it cover gaps that StatsBomb open data and OpenPlay leave
open:

1. **Every event carries all 22 players' positions** (`homePlayers`,
   `awayPlayers`, `ball` from broadcast tracking, with per-player confidence
   and visibility). That is a full-pitch freeze frame on every event, not only
   on shots and passes in 360 matches. It enables:
   * pre-action context for SKM-AQ (Phase 2)
   * option sets (Phase 3)
   * off-ball credit
2. **Expert grades.** PFF grades every player involved in every event, on a
   −2..+2 scale in 0.5 steps, where 0 means "did the job". Grades cover off-ball roles too (blockers, carry
   defenders, positioning sub-grades). This is an independent, human-labelled
   signal of competence, which SKM has never had to validate against. The
   natural test: does SKM competence / SKM-AQ correlate with a player's mean
   PFF grade across the tournament, beyond what VAEP and goals+assists
   explain? (Phase 4 labels.)
3. **Tracking at 29.97 fps** for the whole of every match: off-ball runs,
   pressing and space control.

It covers the same 64 matches as StatsBomb's WC 2022, so the two can be
cross-checked event by event.

## Blockers

* **Licence.** The folder holds no licence or terms file, and the
  specifications are marked "PFFA Acquisition LLC proprietary information".
  Until terms are confirmed, treat it like OpenPlay: research use only, never
  committed, no per-player publication. Check PFF's release announcement for
  the terms it was published under.
* **Access from the cloud session.**
  * The Drive connector reads small files (metadata, rosters, specifications).
  * It can't move the 1–4 GB of match files: content comes back inline as base64.
  * The session's network policy refuses `drive.google.com`.
  * The Drive API on `www.googleapis.com` needs an API key for link-shared files.
  * Any of these would unblock it:
    * download the folder locally and run the loader there
    * allow `drive.usercontent.google.com` in the environment's network settings
    * add a Google API key for `www.googleapis.com` as an environment secret

## Plan once accessible

1. `skm.data.pff`: event JSON → SPADL (PFF possession events map cleanly to
   pass/cross/shot/clearance/challenge/carry), keeping `homePlayers`,
   `awayPlayers` and the grade columns.
2. Link PFF events to StatsBomb WC 2022 events by match, period, time and
   player. This gives a full freeze frame for every StatsBomb action and
   replaces the 360-only D layer.
3. Validation: Spearman between player mean PFF grade and competence /
   SKM-AQ / VAEP / G+A, both overall and within position.
