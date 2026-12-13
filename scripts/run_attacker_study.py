"""Run the Elite Attacker study (SKM-Lite tier) on OpenPlay 2023/24–2025/26.

Design: docs/ELITE_ATTACKER_STUDY.md (pre-registered). Results and every
deviation from the design: docs/ELITE_ATTACKER_RESULTS.md.

    python -c "from skm.study import attackers as st; st.build_all(); st.value_stage(); st.players_stage()"
    python scripts/run_attacker_study.py > study_output.txt

Unit of analysis: player-season (domestic league). Eligible: ≥900 minutes in
an attacking role (ST, W, AM) with an attacking primary role. Confidence
intervals: clustered bootstrap, resampling clubs within cohort (2,000
draws). Primary hypotheses H2 and H5 are Holm-corrected together;
H1, H3 and H4 are exploratory and Holm-corrected among themselves.
Results are reported at cohort level only (no player names exist in
OpenPlay, and per-player numbers are not published; see OPENPLAY_AUDIT.md).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from skm.study import attackers as st

B = 2000
RNG = np.random.default_rng(20261213)
METRICS = {
    "M0_npga90": "M0 npG+A /90",
    "M1_xgxa90": "M1 npxG+xA /90",
    "M2_xt90": "M2 xT /90",
    "M3_vaep90": "M3 VAEP /90",
    "M4_competence": "M4 competence (v4, z)",
    "M4r_competence_rank": "M4r competence (rank-based)",
    "M5_aq90": "M5 SKM-AQ /90",
    "aq_mean": "SKM-AQ per action",
    "aq_rank": "SKM-AQ rank-based (EB-shrunk)",
    "vaep_rank": "VAEP rank-based (EB-shrunk)",
    "aq_lb_rank": "SKM-AQ + low-block, rank-based",
}


# --------------------------------------------------------------------------- helpers


def cluster_boot(df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], cluster: str = "club",
                 strata: str | None = "cohort", n: int | None = None) -> np.ndarray:
    """Bootstrap ``stat`` resampling clusters (within strata)."""
    n = n or B
    groups = {k: g for k, g in df.groupby(strata)} if strata else {"all": df}
    by_cluster = {k: {c: x for c, x in g.groupby(cluster)} for k, g in groups.items()}
    out = np.empty(n)
    for i in range(n):
        parts = []
        for k, clusters in by_cluster.items():
            keys = list(clusters)
            for c in RNG.choice(len(keys), len(keys), replace=True):
                parts.append(clusters[keys[c]])
        out[i] = stat(pd.concat(parts, ignore_index=True))
    return out


def ci(draws: np.ndarray) -> tuple:
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def p_two_sided(draws: np.ndarray) -> float:
    d = draws[~np.isnan(draws)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def role_stratified_diff(df: pd.DataFrame, col: str, a: str, b: str, group: str = "cohort") -> float:
    """Mean(col | a) − mean(col | b), averaged over roles weighted by the pooled role count."""
    diffs, w = [], []
    for _, g in df.groupby("role"):
        x, y = g.loc[g[group] == a, col], g.loc[g[group] == b, col]
        if len(x) and len(y):
            diffs.append(x.mean() - y.mean())
            w.append(len(x) + len(y))
    return float(np.average(diffs, weights=w)) if diffs else np.nan


def line(name: str, est: float, lo: float, hi: float, extra: str = "") -> str:
    return f"  {name:58s} {est:+.4f}  [{lo:+.4f}, {hi:+.4f}] {extra}"


# --------------------------------------------------------------------------- hypotheses


def h1_difficulty(att: pd.DataFrame) -> Dict[str, float]:
    print("\nH1  League difficulty: do PL attackers face harder conditions? (exploratory)")
    att = att.assign(pl=np.where(att["league"] == "Premier League", "PL", "non-PL"))
    p = {}
    for col, label in (("opp_elo", "opponent pre-match Elo (mean per action)"),
                       ("D_mean", "difficulty D on on-ball actions"),
                       ("opp_mean", "situational expectation E[ΔP|X] per action (lower = harder)")):
        def med_diff(d, col=col):
            return d.loc[d.pl == "PL", col].median() - d.loc[d.pl == "non-PL", col].median()
        est = med_diff(att)
        draws = cluster_boot(att, med_diff, strata="pl")
        p[f"H1 {col}"] = p_two_sided(draws)
        print(line(f"PL − non-PL median, {label}", est, *ci(draws), f"p={p[f'H1 {col}']:.3f}"))
        def ab(d, col=col):
            return d.loc[d.cohort == "A", col].median() - d.loc[d.cohort == "B", col].median()
        ab_draws = cluster_boot(att[att.cohort.isin(["A", "B"])], ab)
        print(line(f"  A − B median, {label}", ab(att), *ci(ab_draws)))
    if "opp_elo_rated" in att:
        d = att.assign(opp_elo=att["opp_elo_rated"])
        def med_r(x):
            return x.loc[x.pl == "PL", "opp_elo"].median() - x.loc[x.pl == "non-PL", "opp_elo"].median()
        draws = cluster_boot(d, med_r, strata="pl")
        print(line("  sensitivity: opponent Elo, rated opponents only", med_r(d), *ci(draws)))
    print("  Falsified if the PL−non-PL CI includes 0 (for opponent strength / D, a harder PL means > 0;"
          " for E[ΔP|X], < 0).")
    return p


def h2_quality(att: pd.DataFrame) -> Dict[str, float]:
    print("\nH2  Individual quality: A vs B SKM-AQ under comparable conditions (PRIMARY)")
    ab = att[att.cohort.isin(["A", "B"])]
    p = {}
    for col in ("aq_mean", "M5_aq90"):
        est = role_stratified_diff(ab, col, "A", "B")
        draws = cluster_boot(ab, lambda d, col=col: role_stratified_diff(d, col, "A", "B"))
        p[f"H2 {col}"] = p_two_sided(draws)
        print(line(f"A − B, role-stratified mean {METRICS[col]}", est, *ci(draws), f"p={p[f'H2 {col}']:.3f}"))
    for col in ("M0_npga90", "M1_xgxa90", "M3_vaep90"):
        est = role_stratified_diff(ab, col, "A", "B")
        draws = cluster_boot(ab, lambda d, col=col: role_stratified_diff(d, col, "A", "B"))
        print(line(f"  (context) A − B {METRICS[col]}", est, *ci(draws)))
    print("  AQ conditions on location, clock, score, opponent Elo and role (the matched strata)."
          " Falsified if the CI includes 0.")
    return {"H2 aq_mean": p["H2 aq_mean"]}


def h3_inflation(att: pd.DataFrame) -> Dict[str, float]:
    print("\nH3  System inflation: does team strength inflate output relative to AQ? (exploratory)")
    a = att.copy()
    a["gap"] = a.groupby("season")["M0_npga90"].rank(pct=True) - a.groupby("season")["M5_aq90"].rank(pct=True)
    a["gap1"] = a.groupby("season")["M1_xgxa90"].rank(pct=True) - a.groupby("season")["M5_aq90"].rank(pct=True)
    p = {}
    for col, label in (("gap", "ρ(team pre-season Elo, pct(M0) − pct(AQ))"),
                       ("gap1", "ρ(team pre-season Elo, pct(M1) − pct(AQ))"),
                       ("opp90", "ρ(team pre-season Elo, opportunity E[ΔP|X] /90)")):
        def rho(d, col=col):
            return spearmanr(d["preseason_elo"], d[col], nan_policy="omit")[0]
        draws = cluster_boot(a, rho, strata=None)
        if col == "gap":
            p["H3 gap"] = p_two_sided(draws)
        print(line(label, rho(a), *ci(draws), f"p={p_two_sided(draws):.3f}"))
    print("  Falsified if there is no positive association between team strength and the M0−AQ rank gap.")
    return p


def h4_ceiling(att: pd.DataFrame, col: str = "M5_aq90") -> Dict[str, float]:
    print(f"\nH4  Ceiling vs depth on {METRICS[col]} (exploratory; this is also Experiment E)")
    a = att.assign(pl=np.where(att["league"] == "Premier League", "PL", "non-PL"))

    def summary(d):
        x = d[col].dropna().sort_values(ascending=False)
        return {"median": x.median(), "P90": x.quantile(0.90), "P95": x.quantile(0.95),
                "top10_mean": x.head(10).mean(), "n": len(x)}

    for k, g in a.groupby("pl"):
        s = summary(g)
        print(f"  {k:7s} n={s['n']:4d} median {s['median']:+.4f} P90 {s['P90']:+.4f} P95 {s['P95']:+.4f} "
              f"top-10 mean {s['top10_mean']:+.4f}")
    p = {}
    for q, label in ((0.5, "median"), (0.95, "P95")):
        def qd(d, q=q):
            return d.loc[d.pl == "PL", col].quantile(q) - d.loc[d.pl == "non-PL", col].quantile(q)
        draws = cluster_boot(a, qd, strata="pl")
        p[f"H4 {label}"] = p_two_sided(draws)
        print(line(f"PL − non-PL {label}", qd(a), *ci(draws), f"p={p[f'H4 {label}']:.3f}"))
    # Per-club ceiling (cohort sizes differ: 6 vs 4 clubs) and concentration.
    clubs = a[a.cohort.isin(["A", "B"])].groupby(["cohort", "club"])[col].max().groupby("cohort").agg(["median", "mean"])
    print("  Best attacker per club (median / mean across clubs):",
          {k: (round(r["median"], 4), round(r["mean"], 4)) for k, r in clubs.iterrows()})
    for lg, g in a.groupby("league"):
        top = g.nlargest(max(1, len(g) // 10), col)
        big4 = g.groupby("club")["preseason_elo"].first().nlargest(4).index
        print(f"  {lg:15s} share of league's top-10% AQ held by its 4 highest-Elo clubs: "
              f"{top.club.isin(big4).mean():.0%}")
    print("  Falsified if the median and the top-tier (P95) differences have the same sign.")
    return p


def h5_consistency(ps: pd.DataFrame) -> Dict[str, float]:
    print("\nH5  Domestic ↔ UCL consistency: is AQ more stable across competitions than output? (PRIMARY)")
    dom = ps[ps.eligible]
    ucl = ps[(ps.scope == "ucl") & (ps.minutes >= st.UCL_MIN_MINUTES)]
    m = dom.merge(ucl, on=["player_id", "season"], suffixes=("_dom", "_ucl"))
    m["club"] = m["club_dom"]
    print(f"  attackers with ≥{st.MIN_MINUTES} domestic and ≥{st.UCL_MIN_MINUTES} UCL minutes in a season: {len(m)} "
          f"({m.player_id.nunique()} players, {m.club.nunique()} clubs)")
    p, rhos = {}, {}
    for col in ("M5_aq90", "aq_mean", "M1_xgxa90", "M0_npga90", "M3_vaep90", "M4r_competence_rank"):
        rhos[col] = spearmanr(m[f"{col}_dom"], m[f"{col}_ucl"], nan_policy="omit")[0]
        draws = cluster_boot(m, lambda d, col=col: spearmanr(d[f"{col}_dom"], d[f"{col}_ucl"], nan_policy="omit")[0],
                             strata=None)
        print(line(f"within-player ρ(domestic, UCL) {METRICS[col]}", rhos[col], *ci(draws)))

    def diff(d):
        return (spearmanr(d["M5_aq90_dom"], d["M5_aq90_ucl"], nan_policy="omit")[0]
                - spearmanr(d["M1_xgxa90_dom"], d["M1_xgxa90_ucl"], nan_policy="omit")[0])
    draws = cluster_boot(m, diff, strata=None)
    p["H5 aq−m1"] = float(min(1.0, 2 * (draws <= 0).mean()))  # one-sided direction pre-declared, doubled
    print(line("ρ(AQ/90) − ρ(M1/90)", diff(m), *ci(draws), f"p={p['H5 aq−m1']:.3f}"))
    print("  Falsified if AQ's within-player correlation is not higher than M1's (CI of the difference includes 0"
          " or is negative).")
    return p


def rerun_ranked(att: pd.DataFrame, ps: pd.DataFrame, target: str = "aq_rank",
                 title: str = "H2 and H5 on rank-based SKM-AQ") -> Dict[str, float]:
    """H2 and H5 on a rank-based, EB-shrunk AQ (``target``). Specified after the
    first run, so reported as a separate family, not a replacement for the
    registered tests."""
    print(f"\nRe-run (declared after the first run): {title}")
    p = {}
    ab = att[att.cohort.isin(["A", "B"])]
    for col in (target, f"{target}_raw", "vaep_rank"):
        est = role_stratified_diff(ab, col, "A", "B")
        draws = cluster_boot(ab, lambda d, col=col: role_stratified_diff(d, col, "A", "B"))
        if col == target:
            p[f"H2r {target}"] = p_two_sided(draws)
        print(line(f"H2r A − B, role-stratified {METRICS.get(col, col + ' (unshrunk)')}", est, *ci(draws),
                   f"p={p_two_sided(draws):.3f}"))
    # Dominance check: ranked AQ falls with team strength in every league, and the
    # superclubs dominate their leagues more than the PL top 6 do. Residualise on
    # team Elo relative to the league-season mean (pooled OLS on ranks), then retest.
    league_mean = att.groupby(["league", "season"])["preseason_elo"].transform("mean")
    a2 = att.assign(dominance=att["preseason_elo"] - league_mean)
    print(f"    ρ(team dominance, {target}) = {spearmanr(a2['dominance'], a2[target])[0]:+.3f}; "
          f"mean dominance A {a2.loc[a2.cohort == 'A', 'dominance'].mean():+.0f}, "
          f"B {a2.loc[a2.cohort == 'B', 'dominance'].mean():+.0f} Elo")

    def resid_diff(d):
        X = np.c_[np.ones(len(d)), d["dominance"].to_numpy()]
        y = d[target].to_numpy()
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        d = d.assign(aq_rank_adj=y - X[:, 1] * beta[1])
        return role_stratified_diff(d[d.cohort.isin(["A", "B"])], "aq_rank_adj", "A", "B")
    draws = cluster_boot(a2, resid_diff)
    print(line(f"H2r A − B, {target} adjusted for league dominance", resid_diff(a2), *ci(draws),
               f"p={p_two_sided(draws):.3f}"))
    for c in ("A", "B", "C", "D"):
        print(f"    cohort {c} mean {target} {att.loc[att.cohort == c, target].mean():+.4f}  "
              f"(mean within-season percentile {att.groupby('season')[target].rank(pct=True)[att.cohort == c].mean():.2f})")

    dom = ps[ps.eligible]
    ucl = ps[(ps.scope == "ucl") & (ps.minutes >= st.UCL_MIN_MINUTES)]
    m = dom.merge(ucl, on=["player_id", "season"], suffixes=("_dom", "_ucl"))
    m["club"] = m["club_dom"]
    for col in (target, f"{target}_raw", "vaep_rank", "M1_xgxa90"):
        r = spearmanr(m[f"{col}_dom"], m[f"{col}_ucl"], nan_policy="omit")[0]
        draws = cluster_boot(m, lambda d, col=col: spearmanr(d[f"{col}_dom"], d[f"{col}_ucl"], nan_policy="omit")[0],
                             strata=None)
        print(line(f"H5r within-player ρ(dom, UCL) {METRICS.get(col, col + ' (unshrunk)')}", r, *ci(draws)))

    def diff(d):
        return (spearmanr(d[f"{target}_dom"], d[f"{target}_ucl"], nan_policy="omit")[0]
                - spearmanr(d["M1_xgxa90_dom"], d["M1_xgxa90_ucl"], nan_policy="omit")[0])
    draws = cluster_boot(m, diff, strata=None)
    p[f"H5r {target}−m1"] = float(min(1.0, 2 * (draws <= 0).mean()))
    print(line("H5r ρ(AQ rank) − ρ(M1/90)", diff(m), *ci(draws), f"p={p[f'H5r {target}−m1']:.3f}"))

    # Does the EB shrinkage itself (it scales with action count) drive H5r? Partial out minutes.
    def partial(d, col):
        from numpy.linalg import lstsq
        z = d[[f"{col}_dom", f"{col}_ucl", "minutes_dom", "minutes_ucl"]].rank()
        X = np.c_[np.ones(len(z)), z["minutes_dom"], z["minutes_ucl"]]
        a = z[f"{col}_dom"] - X @ lstsq(X, z[f"{col}_dom"], rcond=None)[0]
        b = z[f"{col}_ucl"] - X @ lstsq(X, z[f"{col}_ucl"], rcond=None)[0]
        return float(np.corrcoef(a, b)[0, 1])
    for col in (target, "M1_xgxa90"):
        print(f"  partial ρ(dom, UCL | minutes in both) {METRICS[col]:30s} {partial(m, col):+.3f}")

    print("\nSensitivity of the re-run by minutes threshold")
    for thr in (600, 900, 1500):
        a = ps[(ps.scope == "league") & (ps.att_minutes >= thr) & ps.role.isin(st.ATTACKING_ROLES)]
        d = role_stratified_diff(a[a.cohort.isin(["A", "B"])], target, "A", "B")
        mm = a.merge(ucl, on=["player_id", "season"], suffixes=("_dom", "_ucl"))
        r = spearmanr(mm[f"{target}_dom"], mm[f"{target}_ucl"])[0]
        r1 = spearmanr(mm["M1_xgxa90_dom"], mm["M1_xgxa90_ucl"])[0]
        print(f"  ≥{thr:4d} min: n={len(a):4d}  H2r A−B {d:+.5f}   H5r n={len(mm):3d} ρ AQ rank {r:+.3f} vs M1 {r1:+.3f}")
    print("  Holm (re-run family):", {k: round(v, 4) for k, v in holm(p).items()})
    return p


def lowblock_diagnostics(att: pd.DataFrame) -> None:
    print("\nLow-block proxies (event-only): do dominant teams' attackers face deeper blocks?")
    league_mean = att.groupby(["league", "season"])["preseason_elo"].transform("mean")
    a = att.assign(dominance=att["preseason_elo"] - league_mean)
    print(f"  ρ(team dominance, opponent defensive-action height faced) = "
          f"{spearmanr(a['dominance'], a['opp_def_height'], nan_policy='omit')[0]:+.3f}")
    print("  mean opponent defensive height faced (m from own goal):",
          a.groupby("cohort")["opp_def_height"].mean().round(1).to_dict())
    for col in ("aq_rank", "aq_lb_rank", "vaep_rank"):
        print(f"  ρ(team dominance, {METRICS[col]:32s}) = {spearmanr(a['dominance'], a[col])[0]:+.3f}")


# --------------------------------------------------------------------------- experiments


def exp_a(att: pd.DataFrame) -> None:
    print("\nExperiment A  Conventional stats vs SKM (eligible attacker-seasons)")
    cols = [c for c in METRICS if c in att]
    r = att[cols].rank().corr()
    print("  Spearman matrix:")
    print(r.round(2).rename(index=METRICS, columns=lambda c: c.split("_")[0]).to_string())
    print("\n  Cohort mean percentile (within season) per metric:")
    pct = att.groupby("season")[cols].rank(pct=True)
    tab = pct.groupby(att["cohort"]).mean().T.rename(index=METRICS)
    print(tab.round(2).to_string())
    # Incremental information of M5 over M3: partial Spearman ρ(AQ, M0 | VAEP).
    from numpy.linalg import lstsq
    z = att[["M5_aq90", "M3_vaep90", "M0_npga90"]].rank()
    res = {}
    for c in ("M5_aq90", "M0_npga90"):
        X = np.c_[np.ones(len(z)), z["M3_vaep90"]]
        res[c] = z[c] - X @ lstsq(X, z[c], rcond=None)[0]
    print(f"\n  partial ρ(AQ, npG+A | VAEP) = {np.corrcoef(res['M5_aq90'], res['M0_npga90'])[0, 1]:+.3f}")


def temporal_stability(ps: pd.DataFrame) -> None:
    print("\nTemporal stability: season-to-season ρ for attackers eligible in consecutive seasons")
    att = ps[ps.eligible]
    pairs = [("2324", "2425"), ("2425", "2526")]
    rows = []
    for s0, s1 in pairs:
        m = att[att.season == s0].merge(att[att.season == s1], on="player_id", suffixes=("_0", "_1"))
        rows.append(m.assign(same_club=m["club_0"] == m["club_1"]))
    m = pd.concat(rows, ignore_index=True)
    m["club"] = m["club_0"]
    print(f"  n = {len(m)} player-season pairs ({int(m.same_club.sum())} at the same club)")
    for col in METRICS:
        r_all = spearmanr(m[f"{col}_0"], m[f"{col}_1"], nan_policy="omit")[0]
        same = m[m.same_club]
        r_same = spearmanr(same[f"{col}_0"], same[f"{col}_1"], nan_policy="omit")[0]
        draws = cluster_boot(m, lambda d, col=col: spearmanr(d[f"{col}_0"], d[f"{col}_1"], nan_policy="omit")[0],
                             strata=None, n=500)
        print(f"  {METRICS[col]:30s} ρ {r_all:+.3f} [{ci(draws)[0]:+.3f}, {ci(draws)[1]:+.3f}]  same club {r_same:+.3f}")


def exp_d(ps: pd.DataFrame) -> None:
    print("\nExperiment D  League movers (PL ↔ other top-5, consecutive eligible seasons)")
    att = ps[ps.eligible]
    rows = []
    for s0, s1 in (("2324", "2425"), ("2425", "2526")):
        m = att[att.season == s0].merge(att[att.season == s1], on="player_id", suffixes=("_0", "_1"))
        rows.append(m)
    m = pd.concat(rows, ignore_index=True)
    movers = m[(m.league_0 != m.league_1) & ((m.league_0 == "Premier League") | (m.league_1 == "Premier League"))]
    stayers = m[m.club_0 == m.club_1]
    print(f"  movers n = {len(movers)} (into PL {int((movers.league_1 == 'Premier League').sum())}, "
          f"out of PL {int((movers.league_0 == 'Premier League').sum())}); same-club stayers n = {len(stayers)}")
    if len(movers) < 8:
        print("  Too few movers for inference.")
        return
    print("  Pre→post rank agreement and mean absolute percentile error (percentiles within season, all eligible):")
    pct = att.copy()
    for col in METRICS:
        pct[col] = att.groupby("season")[col].rank(pct=True)
    key = pct.set_index(["player_id", "season"])
    for col in ("M5_aq90", "aq_mean", "aq_rank", "aq_lb_rank", "vaep_rank", "M1_xgxa90", "M3_vaep90", "M0_npga90"):
        a0 = key.loc[list(zip(movers.player_id, movers.season_0)), col].to_numpy()
        a1 = key.loc[list(zip(movers.player_id, movers.season_1)), col].to_numpy()
        s0 = key.loc[list(zip(stayers.player_id, stayers.season_0)), col].to_numpy()
        s1 = key.loc[list(zip(stayers.player_id, stayers.season_1)), col].to_numpy()
        print(f"  {METRICS[col]:30s} movers ρ {spearmanr(a0, a1)[0]:+.3f}  MAE {np.abs(a0 - a1).mean():.3f}   "
              f"stayers ρ {spearmanr(s0, s1)[0]:+.3f}  MAE {np.abs(s0 - s1).mean():.3f}")
    print("  Success criterion: AQ shows a lower movers' error than M1 and M3.")


def sensitivity(ps: pd.DataFrame) -> None:
    print("\nSensitivity: H2 (A − B, aq_mean) and H5 (ρ dom↔UCL, AQ/90) by minutes threshold")
    for thr in (600, 900, 1500):
        att = ps[(ps.scope == "league") & (ps.att_minutes >= thr) & ps.role.isin(st.ATTACKING_ROLES)]
        ab = att[att.cohort.isin(["A", "B"])]
        d = role_stratified_diff(ab, "aq_mean", "A", "B")
        ucl = ps[(ps.scope == "ucl") & (ps.minutes >= st.UCL_MIN_MINUTES)]
        m = att.merge(ucl, on=["player_id", "season"], suffixes=("_dom", "_ucl"))
        r = spearmanr(m["M5_aq90_dom"], m["M5_aq90_ucl"])[0]
        r1 = spearmanr(m["M1_xgxa90_dom"], m["M1_xgxa90_ucl"])[0]
        print(f"  ≥{thr:4d} min: n={len(att):4d}  H2 A−B {d:+.5f}   H5 n={len(m):3d} ρ AQ {r:+.3f} vs M1 {r1:+.3f}")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study-dir", default=str(st.STUDY_DIR))
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args(argv)
    global B
    B = args.boot
    ps = pd.read_parquet(Path(args.study_dir) / "player_seasons.parquet")
    att = ps[ps.eligible & ps.cohort.notna()].copy()
    print("Elite Attacker study — SKM-Lite, OpenPlay 2023/24–2025/26")
    print(f"eligible attacker-seasons: {len(att)}  players: {att.player_id.nunique()}  clubs: {att.club.nunique()}")
    print(att.groupby("cohort").agg(seasons=("player_id", "size"), clubs=("club", "nunique")).T.to_string())
    print("roles:", att.role.value_counts().to_dict())
    print("cohort A clubs:", sorted(att.loc[att.cohort == "A", "club"].dropna().unique()))

    primary = {}
    primary.update(h2_quality(att))
    primary.update(h5_consistency(ps))
    exploratory = {}
    exploratory.update(h1_difficulty(att))
    exploratory.update(h3_inflation(att))
    exploratory.update(h4_ceiling(att))
    print("\nHolm-adjusted p-values")
    print("  primary:    ", {k: round(v, 4) for k, v in holm(primary).items()})
    print("  exploratory:", {k: round(v, 4) for k, v in holm(exploratory).items()})
    rerun_ranked(att, ps)
    if "aq_lb_rank" in ps:
        lowblock_diagnostics(att)
        rerun_ranked(att, ps, "aq_lb_rank", "H2 and H5 on rank-based SKM-AQ with low-block proxies")
    exp_a(att)
    temporal_stability(ps)
    exp_d(ps)
    sensitivity(ps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
