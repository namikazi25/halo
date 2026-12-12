"""One command for a three-pass paired measurement. Use --verify to replay published scores."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile
import time
import numpy as np

import eval_history as h

PANEL='9deae2a1dbfc2302def587f51136e67e80b72f843587abfcb55608036f6a628b'
RESULTS=h.ROOT/'results/bounded'


def prepare():
    rows=h.read(h.ROOT/'data/bounded.jsonl')
    if len(rows)!=72 or h.digest(rows)!=PANEL:
        raise ValueError('Panel mismatch')
    pairs=defaultdict(list)
    data=[]
    for r in rows:
        other,bot=r['witness']
        g=h.LiarsDice(0)
        g.hands=(tuple(r['hand']),tuple(other))
        opponent=h.make_bot(bot,0)
        for bid in map(h.parse,r['bids']):
            if g.turn==1 and opponent.move(g,1)!=bid:
                raise ValueError('Invalid witness')
            g.apply(bid)
        msg=[dict(role='system',content=h.RULES_TEXT),dict(role='user',content=h.render(g,0))]
        if g.turn or h.digest(msg)!=r['prompt_key']:
            raise ValueError('Prompt mismatch')
        belief=h.marginalized_opponent_posterior(g.hands[0],g.history,0,h.BOTS,h.PRIOR)
        if len(belief)!=r['n'] or not any(b==bot and tuple(other)==o for b,o,_ in belief):
            raise ValueError('Impossible history')
        moves=h.legal_bids(g)+[h.Call()]
        ev=h.score_moves_from_belief_exact(g.hands[0],g.current_bid,
            tuple(m for i,m in g.history if i==0),belief,moves)
        values=dict(zip(map(h.format_move,moves),ev,strict=True))
        gap=max(ev[:-1])-ev[-1]
        if abs(gap)<.03 or abs(gap-r['gap'])>1e-8 or abs(ev[-1]-r['call'])>1e-8:
            raise ValueError('Bad margin')
        earlier=h.parse(r['bids'][1]).face
        rule='CALL'
        if r['hand'].count(earlier)>=g.current_bid.quantity-1:
            rule=next(h.format_move(m) for m in moves[:-1] if m.face==earlier)
        pairs[r['pair']].append((r['bids'],gap))
        data.append(dict(key=r['prompt_key'],msg=msg,pair=r['pair'],values=values,
                         rule=rule,call=gap<0))
    if (set(pairs)!=set(range(36)) or len({x['key'] for x in data})!=72 or
        any(len(v)!=2 or v[0][0]!=v[1][0] or v[0][1]*v[1][1]>=0 for v in pairs.values())):
        raise ValueError('Unbalanced panel')
    return data


def score(p,r,cap):
    if r['key']!=p['key'] or not 0<r['tokens']<=cap or (r['cut_off'] and r['tokens']!=cap):
        raise ValueError('Misalignment or invalid token count')
    move=None if r['cut_off'] else h.parse(r['answer'])
    m=h.format_move(move) if move else None
    legal=m in p['values']
    return dict(key=p['key'],pair=p['pair'],move=m,legal=legal,cut_off=r['cut_off'],
        tokens=r['tokens'],correct=legal and ((m=='CALL')==p['call']),value=p['values'].get(m,0.))


def analyze(data,runs,cap):
    pairs=np.array([[j for j,p in enumerate(data) if p['pair']==i] for i in range(36)])
    draws=np.random.default_rng(20261212).integers(0,36,(10000,36))
    def interval(x):
        a=x[pairs].mean(axis=1)
        return dict(mean=float(a.mean()),ci95=np.quantile(a[draws].mean(1),[.025,.975]).tolist())
    def rate(a):
        return float(a.mean()) if len(a) else None
    def stats(rows):
        bits=np.array([x['correct'] for x in rows],int)
        return dict(correct=int(bits.sum()),rate=rate(bits),legal=sum(x['legal'] for x in rows),
            cutoffs=sum(x['cut_off'] for x in rows),tokens=sum(x['tokens'] for x in rows)/len(rows),
            calls=sum(x['move']=='CALL' and x['legal'] for x in rows),
            correct_calls=sum(x['correct'] and x['move']=='CALL' for x in rows),
            correct_raises=sum(x['correct'] and x['move']!='CALL' for x in rows),
            both=int(bits[pairs].all(axis=1).sum()),value=sum(x['value'] for x in rows)/len(rows))
    def correct(arm):
        return np.array([r['correct'] for r in arm],int)
    def fallback(arm):
        return np.array([r['correct'] if r['legal'] else p['call'] for r,p in zip(arm,data,strict=True)],int)
    def rule_rows(key):
        return [score(p,dict(key=p['key'],tokens=1,cut_off=False,
                 answer='CALL' if key=='always_call' else p['rule']),cap) for p in data]
    rules={k:rule_rows(k) for k in ['always_call','counting']}
    controls={k:{x:v for x,v in stats(a).items() if x!='tokens'} for k,a in rules.items()}
    points=[]
    diff=[]
    for run in runs:
        a,b=run['base'],run['trained']
        common=np.array([x['legal'] and y['legal'] for x,y in zip(a,b,strict=True)])
        x,y=correct(a),correct(b)
        points.append(dict(seed=run['seed'],base=stats(a),trained=stats(b),common=int(common.sum()),
            common_correct=[int(x[common].sum()),int(y[common].sum())],
            fallback_correct=[int(fallback(v).sum()) for v in (a,b)]))
        diff.append(y-x)
    trained=np.mean([correct(r['trained']) for r in runs],axis=0)
    change=interval(np.mean(diff,axis=0))
    vs={k:interval(trained-correct(v)) for k,v in rules.items()}
    return dict(panel=PANEL,cap=cap,points=points,rules=controls,change=change,vs_rules=vs,
        fallback_change=interval(np.mean([fallback(r['trained'])-fallback(r['base']) for r in runs],0)),
        beats_base=bool(change['ci95'][0]>0 and all(d.sum()>0 for d in diff)),
        beats_rules=all(x['ci95'][0]>0 for x in vs.values()))


def replay(data,folder,cap,seeds):
    rows=h.read(folder/'answers.jsonl')
    if len(rows)!=len(data)*2*len(seeds):
        raise ValueError('Unexpected answer count')
    runs=[]
    for seed in seeds:
        run=dict(seed=seed)
        for arm in ('base','trained'):
            seq=[r for r in rows if r['seed']==seed and r['arm']==arm]
            run[arm]=[score(p,r,cap) for p,r in zip(data,seq,strict=True)]
        runs.append(run)
    return analyze(data,runs,cap)


def evaluate(data,out,cap,seeds):
    from eval_hf import (torch,AutoTokenizer,AutoModelForImageTextToText,generate_batch,
                          extract_thinking_and_text,load_and_merge_halo_adapter)
    from huggingface_hub import snapshot_download
    started=time.monotonic()
    torch.set_float32_matmul_precision('high')
    tok=AutoTokenizer.from_pretrained(h.BASE,revision=h.BASE_REV)
    tok.padding_side='left'
    if tok.pad_token is None:
        tok.pad_token='<|endoftext|>'
    prompts=[tok.apply_chat_template(p['msg'],tokenize=False,add_generation_prompt=True,
                                     reasoning_effort='none') for p in data]
    expected=[tok.encode(p,add_special_tokens=False) for p in prompts]
    model=AutoModelForImageTextToText.from_pretrained(h.BASE,revision=h.BASE_REV,
                torch_dtype=torch.bfloat16,device_map='auto')
    adapter=Path(snapshot_download(repo_id=h.ADAPTER,revision=h.ADAPTER_REV,
                          allow_patterns=['adapter_model.safetensors','adapter_config.json']))
    with (adapter/'adapter_model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h.WEIGHTS:
            raise ValueError('Unexpected adapter')
    meta=dict(base=h.BASE_REV,adapter=h.ADAPTER_REV,weights=h.WEIGHTS,gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__),panel=PANEL,inputs=h.digest(expected),seconds={},seeds=seeds,cap=cap)
    answers=[]
    for arm in ('base','trained'):
        if arm=='trained':
            model=load_and_merge_halo_adapter(model,str(adapter),merge=True)
        model.eval()
        for seed in seeds:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            tag=f'{arm}-{seed}'
            start=time.monotonic()
            raw=generate_batch(model,None,tok,prompts,len(data),cap,0.,False)
            records=[]
            for p,ids,(s,plen,n,cut,pids,gids) in zip(data,expected,raw,strict=True):
                if ids!=pids or len(ids)!=plen or len(gids)!=n:
                    raise ValueError('Generation alignment')
                _,answer=extract_thinking_and_text(s)
                # Omit reasoning, including fallback text on unfinished replies.
                r=dict(arm=arm,seed=seed,key=p['key'],tokens=n,cut_off=cut,
                       answer='' if cut else answer,output_sha=h.digest(gids))
                answers.append(r)
                records.append(dict(r,raw=s,prefix512=h.digest(gids[:512])))
            h.append_rows(out/(tag+'.jsonl'),records)
            meta['seconds'][tag]=time.monotonic()-start
            print('Recorded',tag,len(records),meta['seconds'][tag],flush=True)
    h.append_rows(out/'answers.jsonl',answers)
    meta['elapsed']=time.monotonic()-started
    h.write(out/'run.json',meta)
    return replay(data,out,cap,seeds)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    parser.add_argument('--long',action='store_true',help='Original 4096-token sensitivity check, seed 42')
    parser.add_argument('--verify',action='store_true',help='Recompute all published decisions on CPU')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=prepare()
    if args.check:
        perfect=[score(p,dict(key=p['key'],answer=max(p['values'],key=p['values'].get),
                     tokens=1,cut_off=False),512) for p in data]
        cut=[score(p,dict(key=p['key'],answer='CALL',tokens=512,cut_off=True),512) for p in data]
        test=analyze(data,[dict(seed=s,base=cut,trained=perfect) for s in (42,43,44)],512)
        assert test['change']['mean']==1 and test['rules']['always_call']['correct']==36
        print('Checked panel and endpoints',PANEL)
        return
    cap,seeds=(4096,[42]) if args.long else (512,[42,43,44])
    if args.verify:
        out=args.out or RESULTS/str(cap)
        result=replay(data,out,cap,seeds)
        if result!=json.loads((out/'summary.json').read_text()):
            raise ValueError('Replay differs')
    else:
        if args.out:
            out=args.out
            out.mkdir(parents=True,exist_ok=False)
        else:
            out=Path(tempfile.mkdtemp(prefix='tell-eval-'))
        result=evaluate(data,out,cap,seeds)
        h.write(out/'summary.json',result)
    print(out,json.dumps(result,indent=2))


if __name__=='__main__':
    main()
