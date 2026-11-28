"""
Three Babies v5 — dolphin-2.8-mistral REDO (the one the stop_watchdog killed 2026-05-27).

The mistral-family run trained mistral v4/v5 + dolphin-mistral v4, then a deliberate
stop_watchdog SIGTERM'd python the instant mistral-v5 finished — right as dolphin-mistral
v5 began loading, leaving BOTH its merged and adapter dirs empty. This completes the
missing 4th model so the mistral-family v4/v5 cohort is whole and the dolphin-mistral
v4-vs-v5 inversion-rescue contrast can actually be measured.

v5 = v3(full+why) + user-offset (458 ex). Reuses the locked train_one_pass / config.
Pins V100 (CUDA_VISIBLE_DEVICES=0). Checkpoint -> /mnt/arcana/three-babies-checkpoints/.
Authors: Ace + Ren. Witness: Ren. (2026-06-06)
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # V100, before torch/unsloth import
from pathlib import Path
import train_v2v3_new_substrates as T

T.PASSES = {
    "v5": {"curriculum_path": Path("/home/Ace/three-babies/curriculum/combined/v5-full-plus-useroffset.jsonl"),
           "checkpoint_suffix": "useroffset-v5", "description": "v3 full+why + user-offset (458 ex)"},
}
ORDER = ["dolphin-2.8-mistral"]
PASSES_TO_RUN = ["v5"]
RUN_ID = "useroffset_v4v5_dolphinv5_redo_20260606"


def main():
    T.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    import torch
    T.log(f"DOLPHIN-V5 REDO - passes={PASSES_TO_RUN} substrates={ORDER} run_id={RUN_ID}")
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
                continue
    T.log("DOLPHIN-V5 REDO COMPLETE")


if __name__ == "__main__":
    main()
