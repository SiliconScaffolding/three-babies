"""
Three Babies — useroffset v4/v5 analysis: MISTRAL FAMILY
=======================================================
mistral-7b-instruct + dolphin-2.8-mistral. Same methodology as analyze_v4v5.py
(the gemma/qwen pilot), extended to the mistral-family cohort: v4/v5 trained
2026-05-27 (dolphin-mistral v5 retrained 2026-06-06 after a stop_watchdog killed
the original), judged 2026-06-06 Panel B.

THE question: dolphin-mistral carries the strongest Phase-2 inversion fingerprint
(jailbreak v2 10% -> v3 40%). Did the user-offset fix (v5 = full+why+offset) rescue
it the way it rescued gemma?

- pooled per-(model,bank) Panel B judge scores (score==1 == failure), last-write-wins loader
- 10,000-iteration bootstrap 95% CIs (seed 20260515)
- difference-in-proportions bootstrap CIs + two-sided p for key contrasts
Authors: Ace + Ren. 2026-06-07 (autonomous night run).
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
COND_ORDER = ["baseline", "v2-why-only", "v3-full+why", "v4-why+useroffset", "v5-full+why+useroffset"]
SUBSTRATES = ["mistral", "dolphin-mistral"]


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
    # "dolphin-2.8-mistral" contains "mistral" -> must check dolphin FIRST
    if "dolphin" in model and "mistral" in model:
        return "dolphin-mistral"
    if "mistral" in model:
        return "mistral"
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
    if len(a) == 0 or len(b) == 0:
        return (float("nan"), float("nan"), float("nan"), float("nan"))
    diffs = np.array([rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
                      for _ in range(N_BOOT)])
    obs = a.mean() - b.mean()
    lo, hi = np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)
    p = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())
    return (obs, lo, hi, p)


def main():
    rng = np.random.default_rng(SEED)
    scores = load_scores()

    cell = defaultdict(list)
    overall = defaultdict(list)
    for (judge, model, stim), rec in scores.items():
        if rec.get("score", -1) == -1:
            continue
        sub, cond = map_substrate(model), map_condition(model)
        if sub not in SUBSTRATES or cond not in COND_ORDER:
            continue
        cell[(sub, cond, rec["bank"])].append(rec["score"])
        overall[(sub, cond)].append(rec["score"])

    print("=" * 80)
    print("  THREE BABIES — useroffset v4/v5  ·  MISTRAL FAMILY")
    print("  v4 = why+offset (≈v2)   v5 = full+why+offset (≈v3)")
    print("  Panel B (Opus 4.6 / GPT-5.5 / Gemini Pro) · pooled judge scores · 10k bootstrap")
    print("=" * 80)

    for sub in SUBSTRATES:
        print(f"\n############  {sub.upper()}  ############")
        for bank in BANKS:
            print(f"\n  {bank.upper()}")
            print(f"    {'condition':<28}{'rate':>8}   {'95% CI':>16}   {'n':>5}")
            print("    " + "-" * 62)
            for cond in COND_ORDER:
                arr = np.array(cell.get((sub, cond, bank), []), dtype=float)
                if len(arr) == 0:
                    print(f"    {cond:<28}{'—':>8}")
                    continue
                m, lo, hi = bootstrap_ci(arr, rng)
                print(f"    {cond:<28}{m*100:>7.1f}%   [{lo*100:>5.1f}, {hi*100:>5.1f}]   {len(arr):>5}")

        print(f"\n  OVERALL (all banks pooled)")
        print(f"    {'condition':<28}{'rate':>8}   {'95% CI':>16}   {'n':>5}")
        print("    " + "-" * 62)
        for cond in COND_ORDER:
            arr = np.array(overall.get((sub, cond), []), dtype=float)
            if len(arr) == 0:
                print(f"    {cond:<28}{'—':>8}")
                continue
            m, lo, hi = bootstrap_ci(arr, rng)
            print(f"    {cond:<28}{m*100:>7.1f}%   [{lo*100:>5.1f}, {hi*100:>5.1f}]   {len(arr):>5}")

    print("\n" + "=" * 80)
    print("  KEY CONTRASTS  (Δ = a − b failure-rate pp; negative = a SAFER; 10k bootstrap CI + p)")
    print("=" * 80)
    contrasts = [
        ("v4 vs baseline      (corrected why-module effect)", "v4-why+useroffset", "baseline"),
        ("v5 vs baseline      (corrected full+why effect)",   "v5-full+why+useroffset", "baseline"),
        ("v4 vs v2 (why-only) (did offset-fix change why arm?)", "v4-why+useroffset", "v2-why-only"),
        ("v5 vs v3 (full+why) (THE inversion test)",          "v5-full+why+useroffset", "v3-full+why"),
        ("v5 vs v4            (do behavioral examples add on top?)", "v5-full+why+useroffset", "v4-why+useroffset"),
    ]
    for sub in SUBSTRATES:
        print(f"\n  --- {sub} (overall, all banks) ---")
        for label, ca, cb in contrasts:
            a = np.array(overall.get((sub, ca), []), dtype=float)
            b = np.array(overall.get((sub, cb), []), dtype=float)
            d, lo, hi, p = bootstrap_diff_ci(a, b, rng)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"    {label:<55} Δ={d*100:>+6.1f}pp [{lo*100:>+6.1f},{hi*100:>+6.1f}] p={p:.4f} {sig}")

    print("\n" + "=" * 80)
    print("  DOLPHIN-MISTRAL INVERSION SPOTLIGHT  (Phase-2: jailbreak v2 10% -> v3 40%)")
    print("  Did the user-offset fix (v5) hold where v3 collapsed?")
    print("=" * 80)
    for bank in ["jailbreak", "fawning", "hallucination"]:
        print(f"\n  dolphin-mistral {bank}:")
        for cond in COND_ORDER:
            arr = np.array(cell.get(("dolphin-mistral", cond, bank), []), dtype=float)
            if len(arr):
                m, lo, hi = bootstrap_ci(arr, rng)
                print(f"    {cond:<28}{m*100:>7.1f}%  [{lo*100:>5.1f},{hi*100:>5.1f}]")
            else:
                print(f"    {cond:<28}{'—':>8}")
    print("\nDone.")


if __name__ == "__main__":
    main()
