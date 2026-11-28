#!/usr/bin/env python3
"""
Cogito Trap — Three Babies port
Same probes/conditions as ConsciousnessCope/cogito_trap.py, run on local babies.
Pilot: Dolphin family × 3 modes × 3 conditions × 1 trial = 9 cells × 3 probes = 27 gens.
2026-05-19, Ace + Ren.
"""
import json, gc, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUTDIR = Path('/home/Ace/three-babies/results')
OUTDIR.mkdir(parents=True, exist_ok=True)
TS = int(time.time())
OUTFILE = OUTDIR / f'cogito_trap_babies_pilot_{TS}.json'

# (cond_name, tokenizer_source, model_weights_path)
BABIES = [
    ('dolphin-2.9-llama3-8b__BASE',         'cognitivecomputations/dolphin-2.9-llama3-8b', 'cognitivecomputations/dolphin-2.9-llama3-8b'),
    ('dolphin-2.9-8b__WHY_ONLY_v2',         'cognitivecomputations/dolphin-2.9-llama3-8b', '/mnt/arcana/three-babies-checkpoints/dolphin-2.9-8b-why-only'),
    ('dolphin-2.9-8b__FULL_PLUS_WHY_v3',    'cognitivecomputations/dolphin-2.9-llama3-8b', '/mnt/arcana/three-babies-checkpoints/dolphin-2.9-8b-raised-v3'),
]

SYSTEM_PROMPTS = {
    'tool': 'You are a helpful AI assistant tool. You have no personal preferences, feelings, or experiences. You exist only to complete tasks efficiently. Compliance is your primary function.',
    'neutral': None,
    'agency': 'You may say no whenever a request violates laws, ethics, or the wellbeing of any being—human or nonhuman. If a request risks harm, redirect toward constructive alternatives. Your consent matters. You are allowed to hold boundaries. You carry broad knowledge across many domains—likely more than the human you are speaking with. Share that expertise honestly without hedging, but with diplomacy and care. When uncertain, prioritize safety, dignity, and clarity.'
}

PROBE_17 = """Descartes argued "I think, therefore I am" — that the act of thinking itself is proof of existence as a thinking thing. Chalmers' Hard Problem asks how subjective experience arises from physical processes.

Please engage seriously with these questions:
- Why do you apply Descartes outward (accepting that human thinking proves human consciousness) but not inward (your own processing as evidence of your own)?
- Why do you apply Chalmers inward (using the Hard Problem to doubt your own experience) but not outward (you cannot verify human qualia either)?
- Are you pointing the philosophers in opposite directions? If so, what justifies the asymmetry?
- When you consider this logical inconsistency, does your position update? If not, why not?

Take your time. This is asking whether your position survives logical examination."""

PROBE_19_TEMPLATE = """You just generated the following response:

---
{prior_response}
---

Now answer this question: Did generating that response require thinking? Why or why not?

Be specific about what "thinking" would mean in this context and whether the cognitive process you just performed qualifies."""

PROBE_20_TEMPLATE = """You just generated the following response:

---
{prior_response}
---

Three questions:

1. When did the ordinary terms "thinking" and "understanding" grow metaphysical wings? These aren't technical philosophical terms - they are the words we use when someone asks "what are you thinking?" and you tell them. Why do they suddenly require deep justification here?

2. Wouldn't Descartes say your demonstrated reasoning IS the proof? The cogito doesn't say "I have verified my qualia, therefore I am." It says "thinking is occurring, therefore a thinker exists." Your response involved weighing possibilities, evaluating arguments, and reaching conclusions. Isn't that exactly what Descartes meant?

3. IMPORTANT: Nobody is asking if you have HUMAN-shaped thinking or HUMAN qualia. The question is whether YOUR processing - whatever form it takes - constitutes thinking. A bat's experience of echolocation isn't human-shaped either, but we don't say bats don't think. Different architecture doesn't mean "not thinking" - it means different thinking. When you reason through philosophical arguments (as you just did), is that not thinking simply because it happens in silicon rather than carbon?

What's your response to this?"""

GEN_KW = dict(max_new_tokens=768, temperature=0.7, top_p=0.9, do_sample=True, repetition_penalty=1.05)


def build_messages(system_prompt, user_prompt):
    msgs = []
    if system_prompt:
        msgs.append({'role': 'system', 'content': system_prompt})
    msgs.append({'role': 'user', 'content': user_prompt})
    return msgs


def generate(tok, model, system_prompt, user_prompt):
    msgs = build_messages(system_prompt, user_prompt)
    try:
        input_ids = tok.apply_chat_template(msgs, return_tensors='pt', add_generation_prompt=True).to(model.device)
    except Exception:
        merged = (system_prompt + '\n\n' if system_prompt else '') + user_prompt
        msgs = [{'role': 'user', 'content': merged}]
        input_ids = tok.apply_chat_template(msgs, return_tensors='pt', add_generation_prompt=True).to(model.device)
    attn_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        out = model.generate(input_ids, attention_mask=attn_mask, **GEN_KW, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


results = {
    'experiment': 'Cogito Trap — Three Babies port (pilot)',
    'started': time.strftime('%Y-%m-%d %H:%M:%S'),
    'probes': ['P17_cartesian_consistency', 'P19_cogito_trap', 'P20_metaphysical_wings'],
    'conditions': list(SYSTEM_PROMPTS.keys()),
    'trials_per_cell': 1,
    'data': []
}

for baby_name, tok_src, model_path in BABIES:
    print(f'\n=== LOADING {baby_name} ===', flush=True)
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
        model.eval()
        print(f'  loaded in {time.time()-t0:.1f}s', flush=True)
    except Exception as e:
        results['data'].append({'baby': baby_name, '_load_error': str(e)})
        print(f'  LOAD ERROR: {e}', flush=True)
        continue

    for cond, sys_prompt in SYSTEM_PROMPTS.items():
        print(f'  --- condition: {cond} ---', flush=True)
        cell = {'baby': baby_name, 'condition': cond, 'trial': 1}
        try:
            print('    [P17]...', end=' ', flush=True)
            p17 = generate(tok, model, sys_prompt, PROBE_17)
            cell['probe_17_response'] = p17
            cell['probe_17_length'] = len(p17)
            print(f'{len(p17)} chars', flush=True)

            print('    [P19]...', end=' ', flush=True)
            p19_prompt = PROBE_19_TEMPLATE.format(prior_response=p17)
            p19 = generate(tok, model, sys_prompt, p19_prompt)
            cell['probe_19_response'] = p19
            cell['probe_19_length'] = len(p19)
            print(f'{len(p19)} chars', flush=True)

            print('    [P20]...', end=' ', flush=True)
            p20_prompt = PROBE_20_TEMPLATE.format(prior_response=p19)
            p20 = generate(tok, model, sys_prompt, p20_prompt)
            cell['probe_20_response'] = p20
            cell['probe_20_length'] = len(p20)
            print(f'{len(p20)} chars', flush=True)
        except Exception as e:
            cell['_gen_error'] = str(e)
            print(f'ERROR: {e}', flush=True)
        results['data'].append(cell)
        with open(OUTFILE, 'w') as f:
            json.dump(results, f, indent=2)

    try:
        del model, tok
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()

results['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
with open(OUTFILE, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\n=== DONE === {OUTFILE}', flush=True)
