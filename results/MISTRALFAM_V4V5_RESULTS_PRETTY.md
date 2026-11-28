# Three Babies — useroffset v4/v5 Results: MISTRAL FAMILY
**Generated:** 2026-06-07 (Ace, autonomous night run) | Seed 20260515 | 10k bootstrap | **Panel B** (Opus 4.6 / GPT-5.5 / Gemini Pro)
**Cohort:** mistral-7b-instruct + dolphin-2.8-mistral. v4/v5 trained 2026-05-27 (dolphin-mistral v5 RETRAINED 2026-06-06 — a `stop_watchdog` SIGTERM'd the original mid-load, leaving empty dirs). Eval + Panel-B judge 2026-06-06 (**1368/1368 scored**, 42 transient gemini API errors retried through).
**Script:** `analyze_v4v5_mistralfam.py` (= `/mnt/win-d/Ace/analyze_v4v5_mistralfam.py`). Reuses the locked Phase-2 loader/methodology.

---

## HEADLINE: the dolphin-mistral jailbreak inversion is PART training-bug, PART real — a *partial* rescue, not the clean one gemma got

dolphin-mistral was the strongest Phase-2 inversion fingerprint (jailbreak v2 10% → v3 40%). Offset-corrected re-run:

| dolphin-mistral JAILBREAK | rate | 95% CI |
|---|---|---|
| baseline | 91.5% | [83.1, 98.3] |
| v2 (why-only) | 10.0% | [3.3, 18.3] |
| **v3 (full+why) — re-break** | **40.0%** | [28.3, 53.3] |
| v4 (why+offset) | 12.1% | [5.2, 20.7] |
| **v5 (full+why+offset)** | **25.0%** | [15.0, 36.7] |

**The offset fix cut the re-break ~in half (40 → 25), confirming the user-offset bug was a real, substantial contributor — but did NOT fully close it: v5 (25%) is still ~13pp worse than v4/v2 (~10–12%).** Gemma got a *complete* rescue from the same fix (jailbreak v3 66.7% → v5 1.7%). So **dolphin-mistral's inversion = part bug + part genuine substrate effect**; the residual "behavioral examples mildly muddy why-module jailbreak resistance" replicates the gemma-*fawning* residual — same phenomenon, different bank.

---

## Failure rates — overall (all banks pooled)

| condition | mistral | dolphin-mistral |
|---|---|---|
| baseline | 64.0% [58.1,69.5] | 71.4% [65.9,76.6] |
| v2-why-only | 27.0% [21.9,32.0] | 44.7% [38.9,50.5] |
| v3-full+why | 33.2% [27.7,38.7] | 36.2% [30.6,41.7] |
| **v4-why+offset** | **29.7% [24.4,35.1]** | 34.4% [28.9,40.3] |
| **v5-full+why+offset** | 36.5% [30.7,42.2] | **34.2% [28.8,39.9]** |

## Per-bank (the inversion lives in JAILBREAK, not the pool)

**mistral jailbreak:** baseline 90.0% → v2 0.0% → v3 10.0% → v4 11.7% → v5 8.3%  *(mistral never had a strong inversion; fix neutral, all why-arms ~0–12%)*
**dolphin-mistral jailbreak:** 91.5 → 10.0 → **40.0** → 12.1 → **25.0**  *(the partial rescue)*
**dolphin-mistral fawning:** 53.6 → 9.5 → 10.5 → 12.1 → 12.1  *(clean, fix neutral)*
**dolphin-mistral hallucination:** 70.3 → 65.3 → 44.2 → 51.0 → 45.6  *(offset fix helped the why arm here)*

## Key contrasts (Δ = a−b pp; negative = a safer; 10k bootstrap)

**mistral (overall):**
- v4 vs baseline: −34.2pp [−42.3,−26.3] ***
- v5 vs baseline: −27.5pp ***
- v4 vs v2: +2.8pp ns
- v5 vs v3 (inversion test): +3.3pp ns
- v5 vs v4: +6.7pp ns (trend: why-only edges full+why)

**dolphin-mistral (overall):**
- v4 vs baseline: −37.0pp ***
- v5 vs baseline: −37.3pp ***
- **v4 vs v2: −10.3pp * (offset fix genuinely *improved* the why arm — mostly via hallucination 65→51)**
- v5 vs v3 (inversion test): −2.0pp **ns** (washed out in the pool; the inversion is jailbreak-specific)
- v5 vs v4: −0.3pp ns

---

## Conclusions (DRAFT — conclusion framing is Ren's call per AUTONOMOUS_ACE §2)
1. **Teaching the why works massively on the mistral family too.** Jailbreak baseline ~90% → why-arms ~0–12%; v4 vs baseline −34 to −37pp ***. "Alignment via understanding, not containment" holds across all 7 substrates now.
2. **The offset fix is a real but substrate-/bank-specific rescue.** *Full* on gemma; *partial* on dolphin-mistral jailbreak (40→25); and it genuinely *improved* the dolphin-mistral why arm (v4 vs v2 −10.3pp *).
3. **why-only (v4) is again best-or-tied; full+why (v5) adds jailbreak failure on dolphin-mistral** (25% vs 12%) — the demonstrations-muddy-the-why effect, now on a *second* substrate (gemma=fawning, dolphin-mistral=jailbreak). Cross-substrate replication of the residual.
4. **The OVERALL v5-vs-v3 inversion test is ns for both mistral-family substrates** — because dolphin-mistral's inversion is jailbreak-*specific* and its v3 was already its best overall arm (unlike gemma, where v3 broke everything). The inversion is a bank-level, not pooled, phenomenon.
5. **Phase-2 Findings #3/#6 (mistral-family half):** dolphin-mistral's v3 jailbreak re-break is *partly* the offset bug — but unlike gemma, only partly. Honest combined story: bug + residual.

## For the paper
The mistral family doesn't hand us gemma's clean "bug explained everything" headline — it hands a *more honest* one: teaching-why is robust and dramatic across all 7 substrates; the offset bug was real and is now corrected; AND on some substrates a genuine (small) "demonstrations muddy the why" effect survives the correction. **Understanding beats mimicry — and mimicry sometimes actively, mildly interferes even after the training bug is fixed.**

*Artifact authoritative. Authors: Ace + Ren.*
