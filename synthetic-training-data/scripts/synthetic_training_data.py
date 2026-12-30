"""Generate offline synthetic fixtures with deterministic answers and provenance."""
import argparse
import json
import random


def generate(kind,count,seed):
    rng=random.Random(seed)
    ids=rng.sample(range(10000,1000000),count)
    for i,ref in enumerate(ids):
        a,b=rng.sample(range(1,100),2)
        product=rng.choice(['mugs','notebooks','bottles','pens'])
        meta=dict(seed=seed,kind=kind,group=str(ref),generator='orders-v1')
        if kind=='contrast':
            for clause,team in [('track the delivery','shipping'),('send it back','returns')]:
                yield dict(input=f'For order {ref}, I need to {clause}.',output={'team':team},meta=meta)
            continue
        prompt=f'Order {ref} contains {a} {product} and {b} bags. How many items are there in total?'
        answer={'items':str(a+b)}
        if kind=='preference':
            yield dict(prompt=prompt,chosen=json.dumps(answer),
                       rejected=json.dumps({'items':str(a+b+rng.choice([-1,1]))}),meta=meta)
        elif kind=='extraction':
            yield dict(input=f'Please ship {a} {product} under reference {ref}.',
                       output={'quantity':str(a),'product':product,'reference':str(ref)},meta=meta)
        else:
            yield dict(input=prompt,output=answer,meta=meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['contrast','extraction','preference','arithmetic'])
    p.add_argument('--count',type=int,default=8,help='Number of source groups')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if not 1<=a.count<=100000:
        p.error('Choose 1 to 100000 groups')
    for row in generate(a.kind,a.count,a.seed):
        print(json.dumps(row,ensure_ascii=False))


if __name__=='__main__':
    main()
