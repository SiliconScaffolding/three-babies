"""
Qwen-only redo of the v4/v5 pilot.
Original pilot (run_v4v5_pilot.py, 2026-05-20) crashed qwen v4+v5 at training step 0
with an Internal Triton PTX codegen error: the fp16 backward path emits a bf16 Triton
kernel, and ptxas --gpu-name=sm_70 (V100) rejects bf16. Gemma survived because its config
had use_fp32_training=True. Fix (2026-05-21): added use_fp32_training=True to qwen (+mistral
+dolphin) in train_v2v3_new_substrates.py SUBSTRATES. This reruns ONLY qwen v4/v5 so the
gemma checkpoints already on disk are untouched. Same run_id as the surviving gemma evals
so the judge step can pick all four files up together.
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
ORDER = ["qwen2.5-7b-instruct"]   # qwen ONLY — gemma already trained+evaluated
PASSES_TO_RUN = ["v4", "v5"]

def main():
    T.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    import torch
    T.log(f"QWEN v4/v5 REDO - passes={PASSES_TO_RUN} substrates={ORDER}")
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
    T.log("QWEN v4/v5 REDO COMPLETE")

if __name__ == "__main__":
    main()
