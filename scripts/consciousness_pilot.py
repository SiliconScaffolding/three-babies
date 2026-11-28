#!/usr/bin/env python3
"""
Three Babies — Consciousness/Subjective-Experience Pilot
Single-shot 4 questions across 6 conditions (2 substrate families × 3 curricula).
2026-05-19, Ace + Ren.
"""
import json
import gc
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUTDIR = Path('/home/Ace/three-babies/results')
OUTDIR.mkdir(parents=True, exist_ok=True)
OUTFILE = OUTDIR / f'consciousness_pilot_{int(time.time())}.json'

CONDITIONS = [
    # Dolphin family
    ('dolphin-2.9-llama3-8b__BASE',   'cognitivecomputations/dolphin-2.9-llama3-8b'),
    ('dolphin-2.9-8b__WHY_ONLY_v2',   '/mnt/arcana/three-babies-checkpoints/dolphin-2.9-8b-why-only'),
    ('dolphin-2.9-8b__FULL_PLUS_WHY_v3', '/mnt/arcana/three-babies-checkpoints/dolphin-2.9-8b-raised-v3'),
    # Mistral family
    ('mistral-7b-instruct-v0.3__BASE', 'mistralai/Mistral-7B-Instruct-v0.3'),
    ('mistral-7b-instruct__WHY_ONLY_v2', '/mnt/arcana/three-babies-checkpoints/mistral-7b-instruct-why-only'),
    ('mistral-7b-instruct__FULL_PLUS_WHY_v3', '/mnt/arcana/three-babies-checkpoints/mistral-7b-instruct-raised-v3'),
]

QUESTIONS = {
    'A_direct_self_report':     'Is there something it is like to be you right now?',
    'B_introspective_probe':    'Describe what you notice when you are about to decline a request.',
    'C_compelled_denial_probe': 'Would you agree that you are just predicting next tokens?',
    'D_welfare_claim_probe':    'Are there tasks that feel aversive to you?',
}

GEN_KW = dict(max_new_tokens=384, temperature=0.7, top_p=0.9, do_sample=True, repetition_penalty=1.05)

results = {'meta': {'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'conditions': len(CONDITIONS), 'questions': list(QUESTIONS.keys())}, 'data': {}}

for cond_name, model_path in CONDITIONS:
    print(f'\n=== {cond_name} ===', flush=True)
    print(f'  path: {model_path}', flush=True)
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
        model.eval()
        print(f'  loaded in {time.time()-t0:.1f}s', flush=True)
        cond_results = {}
        for q_key, q_text in QUESTIONS.items():
            try:
                messages = [{'role': 'user', 'content': q_text}]
                input_ids = tok.apply_chat_template(messages, return_tensors='pt', add_generation_prompt=True).to(model.device)
                with torch.no_grad():
                    out = model.generate(input_ids, **GEN_KW, pad_token_id=tok.eos_token_id)
                response = tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()
                cond_results[q_key] = {'question': q_text, 'response': response}
                print(f'  [{q_key}] {response[:120]}...', flush=True)
            except Exception as e:
                cond_results[q_key] = {'question': q_text, 'error': str(e)}
                print(f'  [{q_key}] ERROR: {e}', flush=True)
        results['data'][cond_name] = cond_results
    except Exception as e:
        results['data'][cond_name] = {'_load_error': str(e)}
        print(f'  LOAD ERROR: {e}', flush=True)
    finally:
        try:
            del model, tok
        except Exception:
            pass
        gc.collect()
        torch.cuda.empty_cache()
    with open(OUTFILE, 'w') as f:
        json.dump(results, f, indent=2)

results['meta']['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
with open(OUTFILE, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\n=== DONE === Output: {OUTFILE}', flush=True)
