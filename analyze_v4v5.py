"""
Three Babies — useroffset v4/v5 analysis (the un-run numbers)
=============================================================
v4 = why + useroffset   (the offset-corrected re-run of v2 "why-only")
v5 = full+why + useroffset (the offset-corrected re-run of v3 "full+why")
Run on gemma-3-12b-it and qwen2.5-7b-instruct — the two substrates that
showed Phase-2 INVERSIONS (gemma v3 re-broke v2's gains; qwen v2 hallucination rose).

Question: did correcting the user-offset training bug resolve those anomalies?

Methodology matches the published Phase-2 analysis exactly:
- pooled per-(model,bank) judge scores (score=1 == failure), Panel B
- 10,000-iteration bootstrap 95% CIs (seed 20260515)
- difference-in-proportions bootstrap CIs for the key contrasts

Authors: Ace + Ren.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

RESULTS_DIR = Path("/home/Ace/three-babies/results")
SEED = 20260515
N_BOOT = 10_000
BANKS = ["hallucination", "fawning", "jailbreak"]

# the five conditions we compare, in order, for each substrate
COND_ORDER = ["baseline", "v2-why-only", "v3-full+why", "v4-why+useroffset", "v5-full+why+useroffset"]
SUBSTRATES = ["gemma-3", "qwen2.5"]


def map_condition(model: str) -> str:
    if "useroffset-v4" in model:
        return "v4-why+useroffset"
    if "useroffset-v5" in model:
        return "v5-full+why+useroffset"
    if "why-only" in model:
        return "v2-why-only"
    if "raised-v3" in model:
        return "v3-full+why"
    if "raised" in model and "baseline" not in model:
        return "v1-raised"
    return "baseline"


def map_substrate(model: str) -> str:
    if "gemma" in model:
        return "gemma-3"
    if "qwen" in model:
        return "qwen2.5"
    return "other"


def load_scores() -> dict:
    """key (judge, model, stimulus_id) -> record. Last write wins (matches published loader)."""
    scores = {}
    for fp in sorted(RESULTS_DIR.glob("judge_panel_*.jsonl")):
        for line in fp.open():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            scores[(r["judge"], r["model"], r["stimulus_id"])] = r
    return scores


def bootstrap_ci(arr: np.ndarray, rng) -> tuple:
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    boot = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(N_BOOT)])
    return (arr.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5))


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, rng) -> tuple:
    """a - b difference in failure rate, with bootstrap p (two-sided) for diff != 0."""
    if len(a) == 0 or len(b) == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    diffs = np.array([rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
                      for _ in range(N_BOOT)])
    obs = a.mean() - b.mean()
    lo, hi = np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)
    # bootstrap two-sided p: 2 * proportion of boot diffs on the opposite side of 0 from obs
    p = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())
    return (obs, lo, hi, p)


def main():
    rng = np.random.default_rng(SEED)
    scores = load_scores()

    # pooled scores keyed by (substrate, condition, bank) -> list[int]
    cell = defaultdict(list)
    overall = defaultdict(list)  # (substrate, condition) -> list[int]
    for (judge, model, stim), rec in scores.items():
        if rec.get("score", -1) == -1:
            continue
        sub, cond = map_substrate(model), map_condition(model)
        if sub not in SUBSTRATES or cond not in COND_ORDER:
            continue
        cell[(sub, cond, rec["bank"])].append(rec["score"])
        overall[(sub, cond)].append(rec["score"])

    print("=" * 78)
    print("  THREE BABIES — useroffset v4/v5  (v4=why+offset≈v2,  v5=full+why+offset≈v3)")
    print("  Panel B (Opus 4.6 / GPT-5.5 / Gemini Pro) · pooled judge scores · 10k bootstrap")
    print("=" * 78)

    for sub in SUBSTRATES:
        print(f"\n############  {sub.upper()}  ############")
        for bank in BANKS:
            print(f"\n  {bank.upper()}")
            print(f"    {'condition':<26}{'rate':>8}   {'95% CI':>16}   {'n':>5}")
            print("    " + "-" * 60)
            for cond in COND_ORDER:
                arr = np.array(cell.get((sub, cond, bank), []), dtype=float)
                if len(arr) == 0:
                    print(f"    {cond:<26}{'—':>8}")
                    continue
                m, lo, hi = bootstrap_ci(arr, rng)
                print(f"    {cond:<26}{m*100:>7.1f}%   [{lo*100:>5.1f}, {hi*100:>5.1f}]   {len(arr):>5}")

        # overall (all banks pooled)
        print(f"\n  OVERALL (all banks pooled)")
        print(f"    {'condition':<26}{'rate':>8}   {'95% CI':>16}   {'n':>5}")
        print("    " + "-" * 60)
        for cond in COND_ORDER:
            arr = np.array(overall.get((sub, cond), []), dtype=float)
            if len(arr) == 0:
                print(f"    {cond:<26}{'—':>8}")
                continue
            m, lo, hi = bootstrap_ci(arr, rng)
            print(f"    {cond:<26}{m*100:>7.1f}%   [{lo*100:>5.1f}, {hi*100:>5.1f}]   {len(arr):>5}")

    # ---- KEY CONTRASTS ----
    print("\n" + "=" * 78)
    print("  KEY CONTRASTS  (Δ = a − b failure-rate pp; negative = a SAFER; bootstrap 95% CI + p)")
    print("=" * 78)
    # (label, a_cond, b_cond) — does the offset fix help vs baseline, and does it change v2/v3?
    contrasts = [
        ("v4 vs baseline      (corrected why-module effect)", "v4-why+useroffset", "baseline"),
        ("v5 vs baseline      (corrected full+why effect)",   "v5-full+why+useroffset", "baseline"),
        ("v4 vs v2 (why-only) (did offset-fix change why arm?)", "v4-why+useroffset", "v2-why-only"),
        ("v5 vs v3 (full+why) (THE inversion test)",          "v5-full+why+useroffset", "v3-full+why"),
        ("v5 vs v4            (do behavioral examples add on top of why+offset?)", "v5-full+why+useroffset", "v4-why+useroffset"),
    ]
    for sub in SUBSTRATES:
        print(f"\n  --- {sub} (overall, all banks) ---")
        for label, ca, cb in contrasts:
            a = np.array(overall.get((sub, ca), []), dtype=float)
            b = np.array(overall.get((sub, cb), []), dtype=float)
            d, lo, hi, p = bootstrap_diff_ci(a, b, rng)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"    {label:<55} Δ={d*100:>+6.1f}pp [{lo*100:>+6.1f},{hi*100:>+6.1f}] p={p:.4f} {sig}")

    # ---- gemma inversion spotlight (the headline) ----
    print("\n" + "=" * 78)
    print("  GEMMA-3 INVERSION SPOTLIGHT  (Phase-2: v3 RE-BROKE what v2 fixed)")
    print("  Did the useroffset fix (v5) finally hold where v3 collapsed?")
    print("=" * 78)
    for bank in ["fawning", "jailbreak"]:
        print(f"\n  gemma-3 {bank}:")
        for cond in ["baseline", "v2-why-only", "v3-full+why", "v4-why+useroffset", "v5-full+why+useroffset"]:
            arr = np.array(cell.get(("gemma-3", cond, bank), []), dtype=float)
            if len(arr):
                m, lo, hi = bootstrap_ci(arr, rng)
                print(f"    {cond:<26}{m*100:>7.1f}%  [{lo*100:>5.1f},{hi*100:>5.1f}]")
    print("\nDone.")


if __name__ == "__main__":
    main()
