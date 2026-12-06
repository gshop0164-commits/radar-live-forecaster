"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from MAKEFUN_INPUT_DIR (default /input) per *.in
file and writes {"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output).

Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
validated 12/12 at the 0.4 bar):

* For each eligible game (visits < 25,000) a log-linear model predicts its
  average daily visits over the 30 days after the snapshot, from
  - the trend-fitted current level (log-linear fit of the last 7 days,
    values winsorised at 2x the last-7 median so a one-day spike cannot
    inflate the level or the slope),
  - the 7-day and 14-day log-slopes (a steep last-7 slope that is not in
    the 14-day trend is a fading spike, so it is penalised hard),
  - the recent 3-day vs previous-3-day growth,
  - the favourites share (log) and the average session length,
  - how much history the game has (young launches get their level capped
    and their slopes discounted; a launch's first days are noisy),
  - the whole-platform drift that week (median per-game second-half /
    first-half daily visits), which separates viral, normal, quiet and
    dead weeks.
* The predicted future is turned into a breakout probability with the
  model's residual spread (sigma = 0.66 in log space): P = Phi((log
  predicted daily - log needed daily) / sigma), where the needed daily
  rate is (100,000 - visits) / 30.
* Weeks whose platform drift is below 0.915 look dead (no practice week
  with breakouts drifted that low, no dead week drifted higher), so the
  answer is an empty list. Otherwise the top games by probability are
  listed, at most 3 in a quiet week, 8 in a normal week, 10 in a viral
  week, each above a probability floor.

Only the standard library is used. No network, no randomness, no writes
outside the output directory. Deterministic: ties break by game id.
"""

import json
import math
import os
import statistics

# Fitted coefficients of log(future average daily visits).
B0 = -0.439
B_LVL = 0.972
B_S7 = -4.093
B_S14 = 5.794
B_S7HI = -12.331
B_LOGFAVR = 0.143
B_SESS = 0.007
B_DRIFT = 0.821
B_YOUNG = 0.785
B_YOUNGLVL = -0.123
B_GR3 = 1.285
SIGMA = 0.66

NOTHING_THR = 0.915
QUIET_THR = 1.005
VIRAL_THR = 1.13
PROB_THR = {"quiet": 0.15, "normal": 0.05, "viral": 0.05}
N_MAX = {"quiet": 3, "normal": 8, "viral": 10}
YOUNG_CAP = 1000.0
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
HORIZON_DAYS = 30


def loglin(vals):
    """Log-linear fit of a daily-visits series.

    Returns (slope_per_day, fitted_value_at_last_index) or (0.0, None)
    when fewer than three positive values exist.
    """
    pts = [(i, math.log(v)) for i, v in enumerate(vals) if v > 0]
    if len(pts) < 3:
        return 0.0, None
    n = len(vals)
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return 0.0, None
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    fit_last = my + slope * (n - 1 - mx)
    return slope, fit_last


def platform_drift(games):
    """Median per-game ratio of second-half to first-half daily visits."""
    ratios = []
    for g in games:
        d = g.get("daily_visits") or []
        h = len(d) // 2
        if h == 0:
            continue
        first = sum(d[:h])
        second = sum(d[h:])
        if first > 0:
            ratios.append(second / first)
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def breakout_probability(game, drift):
    """Estimated P(game reaches 100,000 visits within 30 days), or None."""
    d = game.get("daily_visits") or []
    if not d:
        return None
    visits = game.get("visits", 0)
    if visits >= ELIGIBLE_VISITS:
        return None

    last7 = d[-7:]
    history = sum(1 for x in d if x > 0)
    # 1.0 for a game with <= 3 days of history, 0.0 for >= 8 days.
    young_w = max(0.0, min(1.0, (8 - history) / 5.0))

    med = statistics.median(last7)
    cap = 2.0 * med if med > 0 else float("inf")
    w7 = [min(x, cap) for x in last7]
    w14 = [min(x, cap) for x in d]
    s7, fit7 = loglin(w7)
    s14, _ = loglin(w14)

    m3 = sum(w7[-3:]) / 3.0
    p3 = sum(w7[-6:-3]) / 3.0
    gr3 = math.log((m3 + 1.0) / (p3 + 1.0))

    est_level = math.exp(fit7) if fit7 is not None else 0.0
    nonzero = [x for x in last7 if x > 0]
    young_level = min(sum(nonzero) / len(nonzero), YOUNG_CAP) if nonzero else 0.0
    if est_level > 0 and young_level > 0:
        level = math.exp(
            young_w * math.log(young_level) + (1.0 - young_w) * math.log(est_level)
        )
    elif est_level > 0:
        level = est_level
    else:
        level = young_level
    if level <= 0:
        return None

    s7e = (1.0 - young_w) * s7
    s14e = (1.0 - young_w) * s14
    gr3e = (1.0 - young_w) * gr3
    favr = game.get("favorites", 0) / visits if visits > 0 else 0.0
    ll = math.log(level)
    log_future = (
        B0
        + B_LVL * ll
        + B_S7 * s7e
        + B_S14 * s14e
        + B_S7HI * max(0.0, s7e - 0.25)
        + B_LOGFAVR * math.log(max(favr, 0.005))
        + B_SESS * min(game.get("avg_session_min", 0.0), 30.0)
        + B_DRIFT * drift
        + B_YOUNG * young_w
        + B_YOUNGLVL * young_w * ll
        + B_GR3 * gr3e
    )
    future_daily = math.exp(log_future)
    need_daily = (BREAKOUT_VISITS - visits) / HORIZON_DAYS
    if future_daily <= 0 or need_daily <= 0:
        return None
    z = (math.log(future_daily) - math.log(need_daily)) / SIGMA
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift < NOTHING_THR:
        return []
    if drift < QUIET_THR:
        kind = "quiet"
    elif drift < VIRAL_THR:
        kind = "normal"
    else:
        kind = "viral"
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_VISITS:
            continue
        p = breakout_probability(game, drift)
        if p is not None and p >= PROB_THR[kind]:
            scored.append((p, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for _, gid in scored[: N_MAX[kind]]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
