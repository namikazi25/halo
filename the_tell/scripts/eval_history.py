"""Compare untuned and adapted Inkling on 36 sets of four history-dependent decisions.

Run from the Halo checkout with python the_tell/scripts/eval_history.py.
Use --check for an entirely local solver and analysis test.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tell.bots import legal_bids, make_bot
from tell.ev import marginalized_opponent_posterior, score_moves_from_belief_exact
from tell.game import LiarsDice
from tell.moves import Call, parse, format_move
from tell.view import RULES_TEXT, render

BASE = "thinkingmachines/Inkling-2-Mini"
BASE_REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
ADAPTER = "namikazii25/inkling2-mini-the-tell-stage2v2-rlvr"
ADAPTER_REV = "a6caf0e3cc9ee776bce0276215ee2293fa1cd9ba"
WEIGHTS = "bb3d6bd6bb3b6febfe67009cd3c5595b3a1b947d058de61a51ccaac4e5ae54d2"
PANEL = "80cc86c3e361d830a87919a611791fe8cd608a1cd8b16cac6edd182844205820"
BOTS = ("bayesian","probability","honest","bold","pressure")
PRIOR = (.35,.20,.15,.20,.10)
MAX_TOKENS = 4096


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def append_rows(path, rows):
    with path.open("x") as f:
        for row in rows:
            print(json.dumps(row,allow_nan=False),file=f)


def prepare():
    rows=read(ROOT/"data/history.jsonl")
    if len(rows)!=144 or digest(rows)!=PANEL:
        raise ValueError("Panel digest mismatch")
    data=[]
    for r in rows:
        other,bot=r["witness"]
        g=LiarsDice(0)
        g.hands=(tuple(r["hand"]),tuple(other))
        opponent=make_bot(bot,0)
        for bid in map(parse,r["bids"]):
            if g.turn==1 and opponent.move(g,1)!=bid:
                raise ValueError("Invalid history")
            g.apply(bid)
        msg=[dict(role="system",content=RULES_TEXT),dict(role="user",content=render(g,0))]
        if g.turn!=0 or digest(msg)!=r["prompt_key"]:
            raise ValueError("Invalid visible state")
        belief=marginalized_opponent_posterior(g.hands[0],g.history,0,BOTS,PRIOR)
        if len(belief)!=r["n"] or not any(b==bot and tuple(other)==h for b,h,_ in belief):
            raise ValueError("Inconsistent posterior")
        moves=legal_bids(g)+[Call()]
        scores=score_moves_from_belief_exact(g.hands[0],g.current_bid,
                   tuple(m for player,m in g.history if player==0),belief,moves)
        values=dict(zip(map(format_move,moves),scores,strict=True))
        gap=max(scores[:-1])-scores[-1]
        if abs(gap-r["gap"])>1e-8 or abs(scores[-1]-r["call"])>1e-8:
            raise ValueError("Incorrect solver values")
        earlier=parse(r["bids"][1])
        count=r["hand"].count(earlier.face)
        shortcut=count>=g.current_bid.quantity-1
        data.append(dict(key=digest(msg),block=r["block"],repeat=r["repeat"],msg=msg,values=values,
                         want_call=gap<0,exception=shortcut!=(gap>0)))
    data.sort(key=lambda r:digest(["history-20261212",r["key"]]))
    if sum(x["exception"] for x in data)!=7 or len({x["key"] for x in data})!=144:
        raise ValueError("Bad comparator or duplicate")
    return data


def score(p, reply):
    if reply["key"]!=p["key"] or not 0<reply["tokens"]<=MAX_TOKENS:
        raise ValueError("Bad reply or order")
    move=None if reply["cut_off"] else parse(reply["text"])
    name=format_move(move) if move else None
    valid=name in p["values"]
    return dict(key=p["key"],block=p["block"],repeat=p["repeat"],exception=p["exception"],
                move=name,legal=valid,cut_off=reply["cut_off"],tokens=reply["tokens"],
                correct=valid and (name=="CALL")==p["want_call"],
                regret=max(p["values"].values())-p["values"].get(name,0.))


def summarize(rows):
    return dict(n=len(rows),complete=sum(all(x["correct"] for x in rows if x["block"]==b)
                    for b in {x["block"] for x in rows}),
                correct=sum(r["correct"] for r in rows),illegal=sum(not r["legal"] for r in rows),
                cutoffs=sum(r["cut_off"] for r in rows),mean_tokens=sum(r["tokens"] for r in rows)/len(rows),
                regret=sum(r["regret"] for r in rows)/len(rows),
                exceptions_correct=sum(r["correct"] and r["exception"] for r in rows),
                rule_hits_lost=sum(not r["correct"] and not r["exception"] for r in rows))


def analyze(data, replies):
    if [r["prompt_sha"] for r in replies["base"]]!=[r["prompt_sha"] for r in replies["trained"]]:
        raise ValueError("Model inputs differ")
    stats,scored={},{}
    for arm in ("base","trained"):
        rows=[score(p,r) for p,r in zip(data,replies[arm],strict=True)]
        scored[arm]=rows
        stats[arm]=summarize(rows)
        stats[arm]["groups"]=[summarize([r for r in rows if r["repeat"]==j]) for j in range(3)]
        stats[arm]["pair_switches_correct"]=sum(all(x["correct"] for x in rows if x["key"] in keys)
            for keys in hand_pairs(data))
    def blocks(arm):
        return [[r for r in scored[arm] if r["block"]==i] for i in range(36)]
    a,b=blocks("base"),blocks("trained")
    valid=[i for i in range(36) if all(r["legal"] for r in a[i]+b[i])]
    diff=np.array([int(all(r["correct"] for r in y))-int(all(r["correct"] for r in x))
                   for x,y in zip(a,b)])
    wins,losses=int((diff>0).sum()),int((diff<0).sum())
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)
    draws=np.random.default_rng(20261212).integers(0,36,(10000,36))
    def interval(v):
        x=np.asarray(v)
        return dict(mean=float(x.mean()),ci95=np.quantile(x[draws].mean(axis=1),[.025,.975]).tolist())
    stats["change"]=dict(complete=interval(diff),improved=wins,regressed=losses,exact_p=p,
                         passes=bool(wins>losses and p<.05),both_legal_blocks=len(valid),
                         both_legal_change=float(diff[valid].mean()) if valid else None,
                         regret=interval([summarize(y)["regret"]-summarize(x)["regret"] for x,y in zip(a,b)]),
                         accuracy=interval([(summarize(y)["correct"]-summarize(x)["correct"])/4 for x,y in zip(a,b)]))
    stats["panel"]=PANEL
    stats["order"]=digest([x["key"] for x in data])
    return stats,scored


def hand_pairs(data):
    groups={}
    for r in data:
        first_line=r["msg"][1]["content"].splitlines()[0]
        groups.setdefault((r["block"],first_line),set()).add(r["key"])
    if len(groups)!=72 or any(len(pair)!=2 for pair in groups.values()):
        raise ValueError("Bad hand pairing")
    return groups.values()


def check(data):
    def synthetic(r,right):
        value=next(m for m in r["values"] if ((m=="CALL")==r["want_call"])==right)
        return dict(key=r["key"],text=value,cut_off=False,tokens=1,prompt_sha=r["key"])
    rows={arm:[synthetic(p,arm=="trained" or p["block"]>=6) for p in data] for arm in ("base","trained")}
    stats,_=analyze(data,rows)
    assert stats["change"]["exact_p"]==.03125 and stats["change"]["improved"]==6
    assert stats["trained"]["complete"]==36 and stats["trained"]["pair_switches_correct"]==72
    assert stats["trained"]["exceptions_correct"]==7
    assert not score(data[0],dict(rows["trained"][0],cut_off=True))["legal"]
    assert not score(data[0],dict(rows["trained"][0],text="BID 1 1"))["correct"]
    print("Verified 144 positions, solver, order and synthetic comparison",stats["order"])


def run(data,out):
    from eval_hf import (torch,AutoTokenizer,AutoModelForImageTextToText,generate_batch,
                         extract_thinking_and_text,load_and_merge_halo_adapter)
    from huggingface_hub import snapshot_download
    started=time.monotonic()
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    tok=AutoTokenizer.from_pretrained(BASE,revision=BASE_REV)
    tok.padding_side="left"
    if tok.pad_token is None:
        tok.pad_token="<|endoftext|>"
    prompts=[tok.apply_chat_template(x["msg"],tokenize=False,add_generation_prompt=True,
                  reasoning_effort="none") for x in data]
    model=AutoModelForImageTextToText.from_pretrained(BASE,revision=BASE_REV,
                 torch_dtype=torch.bfloat16,device_map="auto")
    adapter=Path(snapshot_download(repo_id=ADAPTER,revision=ADAPTER_REV,
                  allow_patterns=["adapter_config.json","adapter_model.safetensors"]))
    with (adapter/"adapter_model.safetensors").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=WEIGHTS:
            raise ValueError("Adapter checksum mismatch")
    meta=dict(base=BASE,base_rev=BASE_REV,adapter=ADAPTER,adapter_rev=ADAPTER_REV,adapter_sha=WEIGHTS,
              torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cap=MAX_TOKENS,seed=42,
              panel=PANEL,timings={})
    for arm in ("base","trained"):
        if arm=="trained":
            model=load_and_merge_halo_adapter(model,str(adapter),merge=True)
        model.eval()
        start=time.monotonic()
        print("Starting",arm,len(prompts),"positions",flush=True)
        raw=generate_batch(model,None,tok,prompts,len(prompts),MAX_TOKENS,0.,False)
        records=[]
        for p,prompt,(s,plen,n,cut,pids,gids) in zip(data,prompts,raw,strict=True):
            if pids!=tok.encode(prompt,add_special_tokens=False) or plen!=len(pids) or n!=len(gids):
                raise ValueError("Input token mismatch")
            _,text=extract_thinking_and_text(s)
            records.append(dict(key=p["key"],text=text,tokens=n,cut_off=cut,prompt_sha=digest(pids),raw=s))
        append_rows(out/(arm+".jsonl"),records)
        meta["timings"][arm]=time.monotonic()-start
        print("Saved",arm,len(records),"replies",flush=True)
    meta["seconds"]=time.monotonic()-started
    write(out/"run.json",meta)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("history_results"))
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    data=prepare()
    if args.check:
        return check(data)
    if not args.replay:
        args.out.mkdir(parents=True,exist_ok=False)
        run(data,args.out)
    replies={arm:read(args.out/(arm+".jsonl")) for arm in ("base","trained")}
    stats,scored=analyze(data,replies)
    if not args.replay:
        write(args.out/"summary.json",stats)
        write(args.out/"moves.json",scored)
    elif json.loads((args.out/"summary.json").read_text())!=stats:
        raise ValueError("Replay differs from stored results")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
