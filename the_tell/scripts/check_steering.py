"""Recompute paired steering contrasts from the archived legal moves. No model required."""
import json
import numpy as np
import eval_history as h
from tell.odds import is_bluff


def check():
    path=h.ROOT/'results/steering'
    def load(name):
        return json.loads((path/(name+'.json')).read_text())
    panel=h.read(path/'panel.jsonl')
    scores=load('analysis')
    moves=load('moves')
    rows=load('calibration')['rows']
    if h.digest(panel)!=scores['panel'] or len(panel)!=150 or len(moves)!=43 or len(rows)!=20:
        raise ValueError('Incomplete archive')
    for i,p in enumerate(panel):
        g=h.LiarsDice(p['seed'])
        for who,move in p['history']:
            if g.turn!=who:
                raise ValueError('Invalid turn')
            g.apply(h.parse(move))
        if (g.turn or tuple(p['own_hand'])!=g.hands[0] or p['match']!=i//2
                or p['history']!=panel[i^1]['history'] or p['group']!=('low','high')[i%2]):
            raise ValueError('Replay mismatch')
        belief=h.marginalized_opponent_posterior(g.hands[0],g.history,0,h.BOTS,h.PRIOR)
        bids=h.legal_bids(g)
        ev=h.score_moves_from_belief_exact(g.hands[0],g.current_bid,(g.history[0][1],g.history[2][1]),
                                          belief,bids+[h.Call()])
        opp=max(v for m,v in zip(bids,ev[:-1],strict=True) if is_bluff(m,g.hands[0])==bool(i%2))
        if max(ev)-max(opp,ev[-1])<.03 or abs(max(ev)-p['best_score'])>1e-8:
            raise ValueError('Bad strategic group')
        for a in moves.values():
            if len(a)!=150 or (a[i] is not None and not g.is_legal(h.parse(a[i]))):
                raise ValueError('Bad move')
    values={}
    matched=0
    for r in rows:
        pair=[r[s]['validation'] for s in (('pos','neg') if r['high']=='pos' else ('neg','pos'))]
        if r['label']=='native':
            ref=pair
        elif all(2/3<=a/b<=1.5 for a,b in zip(pair,ref)):
            matched+=1
    draws=np.random.default_rng(20261212).integers(0,75,(10000,75))
    for r in rows+[dict(label='raw',high='pos')]:
        key=r['label']
        high,low=[moves[key+'_'+x] for x in (('pos','neg') if r['high']=='pos' else ('neg','pos'))]
        z=np.array([int(a=='CALL')-int(b=='CALL') for a,b in zip(high,low,strict=True)])
        delta=z[::2]-z[1::2]
        values[key]=int(delta.sum())
        actual=scores['contrasts'][key]
        np.testing.assert_allclose([z[::2].mean(),z[1::2].mean(),delta.mean()],
            [actual[x]['mean'] for x in ('low_best','high_best','interaction')])
        np.testing.assert_allclose(np.quantile(delta[draws].mean(1),[.025,.975]),actual['interaction']['ci95'])
    rank=1+sum(abs(v)>=abs(values['native']) for k,v in values.items() if k.startswith('orth'))
    if matched!=scores['calibration']['matched'] or rank!=scores['absolute_rank']:
        raise ValueError('Control mismatch')
    print('Verified',len(values),'contrasts. Matched',matched,'controls. Absolute rank',rank)


if __name__=='__main__':
    check()
