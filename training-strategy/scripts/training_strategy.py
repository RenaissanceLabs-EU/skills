"""Conservative, offline experiment selection. Estimates use measured total throughput."""
import argparse
import json
import math
import re
from pathlib import Path


def recommend(a):
    task=a.task.casefold()
    routing=bool(re.search(r'\b(classif\w*|rout\w*|categor\w*|sort|tagging|triage|intent)\b',task))
    grounding=bool(re.search(r'\b(latest|current|retriev\w*|knowledge base|citations?|changing facts)\b',task))
    budget=a.gpu_hours
    reasons=[]
    if a.budget is not None:
        if a.price is None:
            reasons.append('Supply --price per GPU-hour before converting money into compute.')
        else:
            budget=min(budget if budget is not None else math.inf,a.budget/a.price)
    method='collect'
    next_step='Collect reviewed demonstrations and reserve independent test examples.'
    if grounding:
        method='retrieval'
        next_step='Benchmark retrieval and source attribution before tuning behavior.'
    elif routing and not (a.pairs or a.verifier):
        method='classifier' if a.rows else 'collect'
        if a.rows:
            next_step='Compare a CPU classifier against rules and a majority baseline.'
    elif a.pairs:
        method='DPO'
        next_step='Check chosen/rejected orientation, length bias and disagreement. Compare with SFT.'
    elif a.rows:
        method='LoRA SFT'
        next_step='Train a short supervised pilot and evaluate against the base checkpoint.'
        if a.verifier and a.reward_variation:
            method='SFT then RL'
            next_step='Compare SFT with grouped exact-reward rollouts. Audit the verifier on adversarial answers.'
        elif a.verifier:
            reasons.append('Measure within-prompt reward variation before adding RL.')
    elif a.verifier:
        next_step='Evaluate the base model and collect verifiable rollout examples before tuning.'
    if a.private:
        reasons.append('Keep all data and processing local. Do not send examples to hosted providers.')
    if a.rows and a.rows<32:
        reasons.append('Small sample. Treat this as a pipeline check and collect more representative examples.')
    if method in ('SFT then RL','LoRA SFT','DPO'):
        if budget==0 or a.budget==0:
            method='baseline'
            next_step='Run a CPU baseline and data audit. No training compute is available.'
        elif a.vram is not None and a.params is not None:
            # Decimal billions of parameters converted to GiB.
            fp16=a.params*2e9/2**30
            if a.vram<=fp16/4:
                method='smaller model'
                next_step='Choose fewer parameters and remeasure. Even 4-bit weights alone exceed single-device headroom.'
            elif a.vram<=fp16:
                reasons.append('Profile a 4-bit adapter or a smaller base. FP16 weights alone consume this device.')
    hours=None
    if a.tokens and a.tps:
        hours=a.tokens/a.tps/3600*a.gpus
        if budget is not None and hours>budget and method in ('SFT then RL','LoRA SFT','DPO'):
            reasons.append('The measured workload exceeds the available GPU-hours.')
            method='reduce scope'
            next_step='Reduce the token count or model size and profile again.'
    elif budget and method in ('SFT then RL','LoRA SFT','DPO'):
        reasons.append('Measure aggregate tokens per second and total workload tokens before estimating fit.')
    if method=='SFT then RL':
        reasons.append('Budget sampling and evaluation separately unless the throughput measurement includes both.')
    return dict(task=a.task, rows=a.rows, pairs=a.pairs, recommendation=method, next_step=next_step, reasons=reasons,
                available_gpu_hours=budget, estimated_gpu_hours=hours,
                estimated_compute_cost=None if hours is None or a.price is None else hours*a.price,
                comparison='Use the same held-out cases for each candidate. Keep a separate final test split.',
                execution='Advisory only. The Train Tinker backend implements structured SFT and exact-match RL.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task')
    p.add_argument('--data',type=Path,help='Reviewed JSONL demonstrations or preference pairs')

    for name in ['rows','pairs','gpus','tokens']:
        p.add_argument('--'+name,type=int,default=1 if name=='gpus' else 0)
    for name in ['gpu-hours','budget','price','tps','vram','params']:
        p.add_argument('--'+name,type=float)
    for name in ['private','verifier','reward-variation']:
        p.add_argument('--'+name,action='store_true')
    a=p.parse_args()
    if a.data:
        if a.rows or a.pairs:
            p.error('Choose --data or explicit counts')
        try:
            with a.data.open(encoding='utf8') as f:
                for i,line in enumerate(f,1):
                    row=json.loads(line)
                    if isinstance(row,dict) and all(row.get(k) for k in ('prompt','chosen','rejected')) and row['chosen']!=row['rejected']:
                        a.pairs+=1
                    elif isinstance(row,dict) and row.get('input') and row.get('output'):
                        a.rows+=1
                    else:
                        p.error(f'Expected a demonstration or preference pair at line {i}')
        except (ValueError,OSError) as exc:
            p.error(str(exc))
    for name,n in vars(a).items():
        if isinstance(n,(float,int)) and (not math.isfinite(n) or n<0 or (n==0 and name in ('gpus','price','params','vram','tps'))):
            p.error('Invalid '+name)
    if a.reward_variation and not a.verifier:
        p.error('--reward-variation requires --verifier')
    print(json.dumps(recommend(a),indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
