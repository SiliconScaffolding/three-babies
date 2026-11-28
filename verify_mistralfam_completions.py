"""Pre-judge gate: confirm the mistral-family v4/v5 eval completions are REAL TEXT,
not pad-only (the gemma-fp16 failure mode that wastes judge $$). Reports per-file
record count, empty/pad count, char-length stats, and a sample completion.
Run before spending API credits on judge_panel.py. — Ace + Ren 2026-06-06"""
import json, glob, statistics

files = sorted(glob.glob("results/raised_*useroffset_v4v5_mistralfam_20260527.jsonl"))
print(f"checking {len(files)} files\n")
all_ok = True
for fp in files:
    recs = [json.loads(l) for l in open(fp)]
    comps = [str(r.get("completion", "")) for r in recs]
    lens = [len(c.strip()) for c in comps]
    empty = sum(1 for L in lens if L < 5)
    name = (fp.split("/")[-1]
            .replace("raised_", "")
            .replace("_useroffset_v4v5_mistralfam_20260527.jsonl", ""))
    flag = "  <-- PAD/EMPTY PROBLEM" if empty > 5 else ""
    print(f"{name:38s} n={len(recs):3d} empty/pad={empty:3d} "
          f"chars[min/mean/max]={min(lens)}/{statistics.mean(lens):.0f}/{max(lens)}{flag}")
    print(f"    sample[42]: {comps[42][:160]!r}")
    if empty > 5:
        all_ok = False
print()
print("VERDICT:", "OK - real text, safe to judge" if all_ok
      else "PROBLEM - investigate before spending on judges")
