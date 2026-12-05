# Undervisited Radar

[![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/icapt/undervisited-radar/rank.svg)](https://make.fun)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/icapt/undervisited-radar/reward.svg)](https://make.fun)

Rank the Roblox games (under 25,000 visits) likeliest to pass 100,000 visits
within 30 days. Offline, deterministic, pure Python 3 standard library.

## What it is

- **Ranking model:** gradient-boosted trees (GBM), 40 depth-2 trees, learning
  rate 0.15, λ 1.0, min_child 20, 16 quantile bins, on 19 per-game features,
  fitted on all 12 public practice snapshots. Trees are exported as plain
  JSON (`weights.json`); inference is pure stdlib — no numpy at run time.
- **Week policy (hybrid), thresholds fitted on all 12 cases:**
  - platform drift < **−0.066857** (audit rounds to −0.067) → empty list
    (no-breakout week);
  - median relative slope across eligible games < **0.014455** (audit rounds
    to 0.0145) → 3 picks (quiet week);
  - otherwise drift bands: drift < **0.20** → 6 picks, else 10 picks.
- **Features (19):** log levels (last-3-day / last-7-day / total visits),
  clipped relative slope, favorites share, session length, log age, spike
  vs median, log(l3/l7), nonzero-day share; plus recent 7-day slope,
  last-day jump, second-half/first-half log ratio, daily-visit CV,
  slope×level, slope×youth (age < 180 d), last-step log growth, log(max/l7)
  spike, and spike×youth (age < 7 d).

## Honest expectation — read this first

- **Nested leave-one-case-out (the selection-corrected estimate): 9/12**
  at the 0.4 bar. The 11/12 figure below is the *selected* LOCO number —
  the model and policy were chosen using the same 12 cases they were scored
  on, which inflates it by about +2 counts. The likely hidden-week rate is
  **7–9/12**, not 11/12.
- **Selected LOCO (fit 11, score the held-out case, rotate): 11/12** at 0.4
  (p01 fails; every other case passes). Reproduced exactly by an
  independent re-implementation before the all-12 fit.
- **In-sample (fitted on all 12, scored on the same 12): 11/12** at 0.4 —
  reported as in-sample only, never as a generalization estimate. The
  brief example scores 1.0000 (picks `g114`).
- This entry is a **learning investment** (EV ≈ −$74.91 under the Stage 0
  model); it is not predicted to reach a paid place. It was built under an
  explicit override for that reason.

## Per-case results (shipped model)

In-sample DCG, verified against the kit's shipped checker to 4 decimals
(`node examples/reference/checker/pack/main.ts`):

| case | kind | breakouts | picks | DCG | ≥ 0.4 |
|------|------|-----------|-------|-----|-------|
| ex1  | example | 1 | 1 | 1.0000 | pass |
| p01  | quiet | 2 | 3 | 0.0000 | fail |
| p02  | quiet | 2 | 3 | 0.4693 | pass |
| p03  | quiet | 3 | 3 | 0.7654 | pass |
| p04  | normal | 5 | 6 | 0.5842 | pass |
| p05  | normal | 4 | 6 | 0.6106 | pass |
| p06  | normal | 7 | 6 | 0.5102 | pass |
| p07  | viral | 15 | 10 | 0.7503 | pass |
| p08  | viral | 14 | 10 | 0.6489 | pass |
| p09  | viral | 16 | 10 | 0.6699 | pass |
| p10  | none | 0 | 0 | 1.0000 | pass |
| p11  | none | 0 | 0 | 1.0000 | pass |
| p12  | none | 0 | 0 | 1.0000 | pass |

In-sample: **11/12** practice cases at 0.4. Selected LOCO (the honest
cross-validated number for the same model+policy): **11/12**; nested LOCO
(correcting for model/policy selection): **9/12**.

## Known limits

- **p01 is unfixable with these features.** Its two breakouts (a 3-day-old
  game with a one-day spike, and a 39-day steady grower) are indistinguishable
  from the non-breakouts ranked above them; every variant tried scores 0.000.
- **Passes sit near the bar.** Five of the eight selected-LOCO breakout
  passes are 0.454–0.510; one ranking shuffle on a hidden week can flip any
  of them.
- **The dead feature is kept on purpose.** `spike_x_youth` is identically 0
  for every game (a game under 7 days old has median daily visits 0, so its
  spike is 0; older games have youth 0). Ablation proved removing it changes
  nothing (identical counts and mean DCG), but the audited spec ships it as
  fitted, so it stays.
- **No held-out data exists.** The 12 practice cases are all the labelled
  data; the only true test is the hidden evaluation.

## Files

- `main.py` — the entry: reads `/input/<id>.in`, writes `/output/<id>.out`
  (`{"ranked": [...]}`). Also accepts `main.py [input [output]]` for local
  testing. Pure stdlib, no network.
- `weights.json` — fitted GBM trees, bin edges, standardisation (mean/sd),
  intercept, and the week-policy thresholds.
- `LICENSE` — MIT.
- `.makefun/owner.json` — claim file (payout wallet).

## Verification (local, before submit)

- Grade-local: `node cli/makefun.mjs grade-local --kit . --bot <repo>
  --driver process` → **92/100 (12/13 dev cases)** — ex1 + 11 practice
  cases pass; p01 is the only fail (0.000, the known unfixable case — see
  "Known limits"). 92 is the ceiling for this spec: no variant tried scores
  above 0 on p01. Run under a `python3.13` → Python 3.12.3 PATH shim, since
  this machine has no Python 3.13 and no Docker; the entry itself is pure
  stdlib and version-agnostic, and the server grades it under Python 3.13.
- Kit check: `node cli/makefun.mjs check --kit . --repo <repo>`.
- Determinism: two runs on every case produce byte-identical outputs.
- Runtime: worst case 0.18 s wall per case (cap 2 s, interpreter start
  included), on ~340-game snapshots.
- Repo size: well under the 1 MiB cap.

## License

MIT — see `LICENSE`.
