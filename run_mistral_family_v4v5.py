"""
Three Babies v4/v5 — MISTRAL-FAMILY run (mistral-7b-instruct + dolphin-2.8-mistral).
Next cohort after the gemma/qwen pilot. These two carry the v3-worse-than-v2 "inversion
fingerprint" (dolphin-mistral jailbreak v2 10% -> v3 40%; mistral milder) that the
useroffset fix rescued in gemma. Reuses the locked train_one_pass / config.
v4 = v2(why-only) + user-offset.  v5 = v3(full+why) + user-offset.
Both substrates have use_fp32_training=True (V100 sm_70 can't compile bf16 PTX).
Pins V100 (CUDA_VISIBLE_DEVICES=0). Checkpoints -> /mnt/arcana/three-babies-checkpoints/.
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # V100, before torch/unsloth import
from pathlib import Path
import train_v2v3_new_substrates as T

T.PASSES = {
    "v4": {"curriculum_path": Path("/home/Ace/three-babies/curriculum/why-module/v4-why-plus-useroffset.jsonl"),
           "checkpoint_suffix": "useroffset-v4", "description": "v2 why-only + user-offset (187 ex)"},
    "v5": {"curriculum_path": Path("/home/Ace/three-babies/curriculum/combined/v5-full-plus-useroffset.jsonl"),
           "checkpoint_suffix": "useroffset-v5", "description": "v3 full+why + user-offset (458 ex)"},
}
ORDER = ["mistral-7b-instruct", "dolphin-2.8-mistral"]
PASSES_TO_RUN = ["v4", "v5"]
RUN_ID = "useroffset_v4v5_mistralfam_20260527"

def main():
    T.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    import torch
    T.log(f"MISTRAL-FAMILY v4/v5 - passes={PASSES_TO_RUN} substrates={ORDER} run_id={RUN_ID}")
    T.log(f"torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0)}")
    for pn in PASSES_TO_RUN:
        cur = T.load_curriculum(T.PASSES[pn]["curriculum_path"])
        for label in ORDER:
            try:
                ckpt = T.train_one_pass(label, T.SUBSTRATES[label], pn, T.PASSES[pn], cur)
                T.log(f"SUCCESS {label} {pn} -> {ckpt}")
            except Exception as e:
                T.log(f"FAILED {label} {pn}: {e}", stream=sys.stderr)
                import traceback; traceback.print_exc()
                T.log("Continuing to next substrate/pass...")
                continue
    T.log("MISTRAL-FAMILY v4/v5 TRAINING COMPLETE")

if __name__ == "__main__":
    main()
