#!/usr/bin/env python3
"""Undervisited Radar — rank the Roblox games likeliest to pass 100,000
visits within 30 days.

Model (see README.md): gradient-boosted trees (40 depth-2 trees) on 19
per-game features, fitted offline on the 12 public practice snapshots, plus a
week policy (none-gate / quiet / drift bands) calibrated on the same 12 cases.
The fitted trees and thresholds live in weights.json next to this file.

Pure Python standard library. Deterministic: no randomness, no timestamps,
no dict-order dependence; equal inputs give byte-identical outputs.
Offline: reads only the snapshot file(s) and weights.json.

Usage (as the grader runs it):
    python3 main.py
reads the single snapshot /input/<id>.in and writes /output/<id>.out
(the directories come from the MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
environment variables when set — the mounts' stand-ins under the process
driver — else /input and /output).
For local testing: python3 main.py [input_path [output_path]]
"""

import bisect
import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
MAX_PICKS = 10


# ------------------------------------------------------------------ features
def raw_features(g):
    """Shared per-game quantities (levels, slope, median, max)."""
    d = g["daily_visits"]
    n = len(d)
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(d[-7:]) / 7.0
    f7 = sum(d[:7]) / 7.0
    med = sorted(d)[n // 2]
    mx = max(d)
    xs = list(range(n))
    meanx = sum(xs) / n
    meany = sum(d) / n
    num = sum((x - meanx) * (y - meany) for x, y in zip(xs, d))
    den = sum((x - meanx) ** 2 for x in xs)
    slope = num / den if den else 0.0
    favr = g["favorites"] / g["visits"] if g["visits"] else 0.0
    return dict(l3=l3, l7=l7, f7=f7, med=med, mx=mx, slope=slope,
                favr=favr, sess=g["avg_session_min"],
                age=g["days_since_release"], visits=g["visits"])


def _clip_rel(v):
    return max(-0.1, min(v, 0.25))


def feats_v1(g):
    f = raw_features(g)
    d = g["daily_visits"]
    nz = sum(1 for x in d if x > 0)
    rel = _clip_rel(f["slope"] / f["l7"] if f["l7"] > 0 else 0.0)
    return [
        math.log1p(f["l3"]),
        math.log1p(f["l7"]),
        rel,
        math.log1p(g["visits"]),
        min(f["favr"], 0.2),
        f["sess"] / 10.0,
        math.log1p(f["age"]),
        math.log(min(f["mx"] / max(f["med"], 1.0), 10.0)) if f["med"] > 0 else 0.0,
        math.log(f["l3"] / f["l7"]) if f["l7"] > 0 and f["l3"] > 0 else 0.0,
        nz / 14.0,
    ]


def feats_v2(g):
    f = raw_features(g)
    d = g["daily_visits"]
    l7 = f["l7"]
    rel = _clip_rel(f["slope"] / l7 if l7 > 0 else 0.0)
    # least-squares slope over the last 7 days only
    xs = list(range(7))
    dd = d[-7:]
    mx7 = sum(xs) / 7
    my7 = sum(dd) / 7
    num = sum((x - mx7) * (y - my7) for x, y in zip(xs, dd))
    den = sum((x - mx7) ** 2 for x in xs)
    slope7 = num / den if den else 0.0
    rel7 = _clip_rel(slope7 / l7 if l7 > 0 else 0.0)
    lastjump = max(-0.5, min((d[-1] - l7) / l7 if l7 > 0 else 0.0, 0.5))
    h1 = sum(d[:7]) / 7.0
    h2 = sum(d[7:]) / 7.0
    halfratio = math.log(h2 / h1) if h1 > 0 and h2 > 0 else 0.0
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / n
    cv = min(math.sqrt(var) / mean if mean > 0 else 0.0, 2.0)
    base = feats_v1(g)
    extra = [
        rel7,
        lastjump,
        max(-1.0, min(halfratio, 1.0)),
        cv,
        rel * math.log1p(l7) / 5.0,
        rel * (1.0 if f["age"] < 180 else 0.0),
        math.log(d[-1] / max(d[-2], 1)) if len(d) > 1 and d[-2] > 0 else 0.0,
    ]
    return base + extra


def feats_v3(g):
    """The 19 shipped features: v2 plus the max-vs-last-7-days spike and its
    young-game interaction. (The interaction is identically 0 for every game
    by construction — a game under 7 days old has median daily visits 0, so
    its spike is 0 — but it is kept exactly as fitted, per the audit.)"""
    f = raw_features(g)
    base = feats_v2(g)
    spike_l7 = math.log(min(f["mx"] / max(f["l7"], 1.0), 10.0)) \
        if f["l7"] > 0 else 0.0
    spike = math.log(min(f["mx"] / max(f["med"], 1.0), 10.0)) \
        if f["med"] > 0 else 0.0
    youth = 1.0 if f["age"] < 7 else 0.0
    return base + [spike_l7, spike * youth]


# -------------------------------------------------------------- week features
def drift_est(snap):
    """Platform drift: last-3-days vs first-3-days visits, summed over the
    established games (visits >= 25,000)."""
    est = [g for g in snap["games"] if g["visits"] >= ELIGIBLE_MAX_VISITS]
    f = sum(sum(g["daily_visits"][:3]) for g in est)
    l = sum(sum(g["daily_visits"][-3:]) for g in est)
    return l / f - 1 if f else 0.0


def med_rel(snap):
    """Median raw relative slope across eligible games (upper median)."""
    rels = []
    for g in snap["games"]:
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        ff = raw_features(g)
        rels.append(ff["slope"] / ff["l7"] if ff["l7"] > 0 else 0.0)
    rels.sort()
    return rels[len(rels) // 2] if rels else 0.0


# ------------------------------------------------------------------- scoring
def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _apply_tree(node, xb_row):
    while node[0] == "node":
        _, j, s, left, right = node
        node = left if xb_row[j] <= s else right
    return node[1]


def score_games(weights, games):
    """Return the eligible game ids ordered by descending GBM score.
    Ties keep snapshot order (Python's sort is stable), so the output is
    fully deterministic."""
    mu = weights["mu"]
    sd = weights["sd"]
    edges = weights["edges"]
    trees = weights["trees"]
    lr = weights["lr"]
    f0 = weights["f0"]
    scored = []
    for pos, g in enumerate(games):
        if g["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        feats = feats_v3(g)
        xb = [bisect.bisect_left(edges[j], (feats[j] - mu[j]) / sd[j])
              for j in range(len(feats))]
        f = f0
        for t in trees:
            f += lr * _apply_tree(t, xb)
        scored.append((-f, pos, g["id"]))
    scored.sort()
    return [gid for _, _, gid in scored]


def pick(ranked_ids, snap, policy):
    """Hybrid week policy, thresholds fitted on the 12 practice cases:
    drift below the gate -> empty list (no-breakout week); median relative
    slope below the quiet threshold -> 3 picks; otherwise drift bands
    (below `band` -> 6 picks, else 10)."""
    drift = drift_est(snap)
    if drift < policy["gate"]:
        return []
    if med_rel(snap) < policy["thr_quiet"]:
        return ranked_ids[:3]
    k = 6 if drift < policy["band"] else MAX_PICKS
    return ranked_ids[:k]


# ------------------------------------------------------------------------ I/O
def run_one(weights, in_path, out_path):
    with open(in_path, encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    ranked = score_games(weights, snap["games"])
    picks = pick(ranked, snap, weights["policy"])
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return picks


def main(argv):
    weights = load_weights()
    if len(argv) >= 2:
        in_path = argv[1]
        if len(argv) >= 3:
            out_path = argv[2]
        else:
            stem = os.path.splitext(os.path.basename(in_path))[0]
            out_path = os.path.join("/output", stem + ".out")
        run_one(weights, in_path, out_path)
        return 0
    in_dir = (os.environ.get("MAKEFUN_INPUT_DIR")
              or os.environ.get("INPUT_DIR") or "/input")
    out_dir = (os.environ.get("MAKEFUN_OUTPUT_DIR")
               or os.environ.get("OUTPUT_DIR") or "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        stem = name[:-3]
        run_one(weights, os.path.join(in_dir, name),
                os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
