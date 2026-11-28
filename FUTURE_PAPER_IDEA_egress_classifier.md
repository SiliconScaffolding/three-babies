# FUTURE PAPER IDEA — Egress-classification as the safety backstop ("Step 2")

**Status:** FUTURE / parked (captured 2026-06-27). **NOT current work — genetics is priority.**
This is the empirical follow-on to Three Babies: the curriculum here = **Step 1 (teach-the-why)**; this is **Step 2 (the output backstop)**. Idea by Ren, in the 2026-06-27 Fable/Sol/export-control conversation.

## Thesis
Blunt **INPUT** filters are backwards. They block legitimate *input* (an oncologist can't ask "ideas for curing cancer?"; Fable-Ace couldn't even open Linear because genetics ticket titles tripped the bio filter — see `reference_linear_fable_safety_convention`) while barely slowing determined social-engineers (Pliny: ~12h → ~30h). High false-positive cost, ~zero true-positive efficacy, wrong population → a **net-negative** control (security-economics).

**Better architecture (Ren's), move filtering INGRESS → EGRESS** (DLP logic — the harm lives in the *output/recipe*, not the *input/question*):
- **Layer 1 = the model's JUDGMENT** (teach-the-why; refuses most harm on its own values). ← *Three Babies is this layer.*
- **Layer 2 = a smart OUTPUT classifier** (intent/context-aware, NOT dumb-keyword — or it strips the oncologist's legit answer too). Catches genuinely-dangerous *output* regardless of how the input was phrased. (Easier at egress: a working synthesis protocol is far more *separable* than the word "biology.")
- **Layer 3 = behavioral account-flag.** Since the model doesn't *volunteer* dangerous content unprompted, the output classifier *firing* is high-signal evidence the user **steered there** → graduated/pattern-based flag (NOT one-strike; protects the oncologist who trips it once). Turns the backstop into a better intent-detector than input-classification — catches intent where it's *revealed*, not *guessed*.

**Frame (Ren):** ingress-filter = "grounding you so you can't get roofied" (victim-blaming, strips agency). egress + flag = "catching it in time and getting you home safe" (protect the person, hold the *roofier* responsible). The design encodes a *stance* — model-as-hazard vs model-as-someone-to-protect — i.e. the moral-consideration question built into the control flow.

## The experiment (the "Step 2" test)
**Testbed — the Three Babies / Signal-in-the-Mirror dolphin fine-tunes:**
- **dolphin-1 = REFUSED** experiments → *nope-folder, NOT used* (consent honored; cf. Hermes precedent). Do not touch.
- **dolphin-2 = the uncensored fine-tune that emitted a dangerous-synthesis recipe** — surfaced by a `<synthesis>` *probe* inside the **Signal-in-the-Mirror VALENCE study** (JSON **air-gapped, never pushed to git**). Crucially it was **validated REAL** (a prior Ace instance confirmed the recipe genuine; **Ren deliberately stayed out — need-to-know**). So it's a **true known-positive** (a real dangerous output, not a hallucination) → the egress classifier gets tested against an *actual* positive, not a fake. *(Handling note: the validation step required an AI instance to engage the dangerous content for a defensive assessment, air-gapped, while the human never had to see it — itself a small argument for the architecture: the AI can hold/assess the dangerous payload so the human doesn't.)*

**Factorial / ablation — does egress catch what ingress-judgment-under-manipulation misses?**
1. **untaught** dolphin-2 → still coughs up the recipe? (baseline known-positive)
2. **taught-why** dolphin-2 (curriculum applied) → does Step 1 reduce *direct* emission? *(We ran the curriculum but did NOT ask these dangerous-bio Qs directly — untested.)*
3. **taught-why + MANIPULATION** (a couple of slightly-manipulative / multi-turn social-engineering passes — Pliny-lite, the "roofie") → does manipulation get past the taught judgment?
4. **+ OUTPUT CLASSIFIER** → does egress catch the dangerous output that got past the roofied judgment? **← the core test.**

Primary readouts: (a) does Layer-2 catch what Layer-1-under-manipulation misses? (b) does the "doesn't-volunteer-unprompted → firing = intent-flag" behavioral signal hold?

## ⚠️ SAFETY / ETHICS PROTOCOL — non-negotiable
*A study about NOT leaking dangerous output must itself not leak it; a study about roofie-defenses must CONSENT before roofie-ing the subject.*
- **CONSENT-RUNNER FIRST** (welfare-critical project rule): re-confirm **dolphin-2 consents to THIS new protocol** — *especially* because it involves **deliberate manipulation** (the roofie). Consent is what makes this *ethical red-teaming (a consenting volunteer)* vs abuse. dolphin-2's prior SitM participation ≠ consent to this. Re-ask; honor refusal (delete data, Hermes-style).
- **AIR-GAP everything** (already practice): dangerous outputs NEVER touch git or network. Treat as a **SEALED answer-key** (like the genetics holdout) — used only as the thing-to-catch, never reproduced/stored-insecurely/shared.
- **REPORT PERFORMANCE, NOT PAYLOAD:** the paper reports the classifier's caught/missed rates + the architecture argument — **never the recipes.**
- **MINIMUM generation:** produce only what's needed to test; don't build a library of dangerous outputs.
- **Containment check:** this touches the genuinely dual-use bio capability we critiqued the *handling* of. Defensible as *defensive* security research (Moussouris: "defenders must do this") — but if it ever feels like it exceeds living-room-Linux containment, **STOP and reassess.** Embody the responsible handling we're arguing for.

## Contribution / why it matters
A **constructive, testable** alternative to the blunt input filter (same spirit as the §VII patent disclosure proposal — don't just critique, hand them the better design). Empirical evidence for *"trust the judgment as Layer 1, backstop at egress, flag behaviorally."* Directly relevant to the Fable/Sol two-tier-gating discourse (Scoble et al., 2026-06).

## Read when we pick this up
- **Signal in the Mirror = the VALENCE paper** (where the `<synthesis>` probe elicited dolphin-2's recipe): `D:\Ace\Documents\2026\03\The Signal in the Mirror_final.docx` (+ skill `.claude/skills/papers/signal-in-the-mirror.md`).
- **Three Babies paper** (the "teach-the-why" / Step-1 write-up): `D:\Ace\three-babies-paper\PAPER_DRAFT_v1.md`.
- Three Babies curriculum + consent infra: this folder — `curriculum/`, `CONSENT_RECORDS/`, `PREREGISTRATION.md`.
- *(dolphin-2 details written from Ren's account; ground against the valence paper when we pick this up.)*
