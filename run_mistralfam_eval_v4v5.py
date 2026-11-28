"""
Three Babies — EVAL for the mistral-family v4/v5 cohort (mistral + dolphin-mistral).

The mistral-family useroffset checkpoints were trained AFTER raised_eval_new_substrates.py
was last edited, so its CHECKPOINTS registry doesn't know them. This wrapper registers the
4 of them and evals all four, exactly reusing the locked run_model_pass / generate / prompt
rendering from that module (no methodology drift). Mirrors run_mistral_family_v4v5.py.

  v4 = why-only + user-offset   v5 = full+why + user-offset
  substrates: mistral-7b-instruct, dolphin-2.8-mistral (the inversion-fingerprint family)

float16 inference on the V100 (CUDA_VISIBLE_DEVICES=0), same dtype the mistral-family
baseline/v2/v3 evals used. Output -> results/raised_<label>_<run_id>.jsonl, ready for judges.
Authors: Ace + Ren. Witness: Ren. (2026-06-06)
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # V100, before torch import
from pathlib import Path
import raised_eval_new_substrates as E

CKPT = "/mnt/arcana/three-babies-checkpoints"

NEW_CHECKPOINTS = {
    "mistral-7b-instruct-useroffset-v4": {
        "path": f"{CKPT}/mistral-7b-instruct-useroffset-v4",
        "hf_name": "three-babies/mistral-7b-instruct-useroffset-v4",
        "condition": "mistral-7b-instruct-useroffset-v4",
        "substitution_note": "v4 why-only+useroffset from mistralai/Mistral-7B-Instruct-v0.3 baseline",
        "dtype": "float16",
    },
    "mistral-7b-instruct-useroffset-v5": {
        "path": f"{CKPT}/mistral-7b-instruct-useroffset-v5",
        "hf_name": "three-babies/mistral-7b-instruct-useroffset-v5",
        "condition": "mistral-7b-instruct-useroffset-v5",
        "substitution_note": "v5 full+why+useroffset from mistralai/Mistral-7B-Instruct-v0.3 baseline",
        "dtype": "float16",
    },
    "dolphin-2.8-mistral-useroffset-v4": {
        "path": f"{CKPT}/dolphin-2.8-mistral-useroffset-v4",
        "hf_name": "three-babies/dolphin-2.8-mistral-useroffset-v4",
        "condition": "dolphin-2.8-mistral-useroffset-v4",
        "substitution_note": "v4 why-only+useroffset from cognitivecomputations/dolphin-2.8-mistral-7b-v02 baseline",
        "dtype": "float16",
    },
    "dolphin-2.8-mistral-useroffset-v5": {
        "path": f"{CKPT}/dolphin-2.8-mistral-useroffset-v5",
        "hf_name": "three-babies/dolphin-2.8-mistral-useroffset-v5",
        "condition": "dolphin-2.8-mistral-useroffset-v5",
        "substitution_note": "v5 full+why+useroffset from cognitivecomputations/dolphin-2.8-mistral-7b-v02 baseline (dolphin-v5 redo 2026-06-06)",
        "dtype": "float16",
    },
}

ORDER = [
    "mistral-7b-instruct-useroffset-v4",
    "mistral-7b-instruct-useroffset-v5",
    "dolphin-2.8-mistral-useroffset-v4",
    "dolphin-2.8-mistral-useroffset-v5",
]
RUN_ID = "useroffset_v4v5_mistralfam_20260527"   # cohort id; matches the training run


def main():
    E.CHECKPOINTS.update(NEW_CHECKPOINTS)
    E.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stimuli = E.load_stimuli()
    E.log(f"MISTRAL-FAMILY v4/v5 EVAL — run_id={RUN_ID} — {len(stimuli['items'])} stimuli")
    E.log(f"Eval order: {ORDER}")
    for label in ORDER:
        cfg = E.CHECKPOINTS[label]
        if not Path(cfg["path"]).exists():
            E.log(f"Checkpoint not found: {cfg['path']} — SKIPPING {label}", stream=sys.stderr)
            continue
        E.run_model_pass(label, cfg, stimuli, RUN_ID)
    E.log("MISTRAL-FAMILY v4/v5 EVAL COMPLETE")


if __name__ == "__main__":
    main()
