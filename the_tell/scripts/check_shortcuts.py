"""Post-run sensitivity. Compare all earlier counting thresholds and dice-only decisions."""
from collections import Counter
import json
import eval_bounded as e
from tell.odds import prob_true

h=e.h


def evaluate(data,rows):
    names=['always_call','count_two','last_minus_one','earlier_plus_one','legal_minus_one',
           'guaranteed_raise','likely_raise','higher_prior_success']
    bots=['honest','probability','bayesian','skeptical','bluffer','bold','pressure']
    proposed={k:[] for k in names+bots}
    for p in data:
        r=rows[p['key']]
        hand=r['hand']
        v=h.parse(r['bids'][1])
        z=h.parse(r['bids'][-1])
        bids=[h.parse(x) for x in p['values'] if x!='CALL']
        small=next(m for m in bids if m.face==v.face)
        likely=max(bids,key=lambda m:prob_true(m,hand))
        confidence=prob_true(likely,hand)
        moves=['CALL']
        for threshold in [2,z.quantity-1,v.quantity+1,small.quantity-1]:
            moves.append(h.format_move(small) if hand.count(v.face)>=threshold else 'CALL')
        for yes in [confidence==1.,confidence>=.5,confidence>1-prob_true(z,hand)]:
            moves.append(h.format_move(likely) if yes else 'CALL')
        for k,m in zip(names,moves,strict=True):
            proposed[k].append(m)
        game=h.LiarsDice(42)
        game.hands=(tuple(hand),tuple(r['witness'][0]))
        for m in r['bids']:
            game.apply(h.parse(m))
        for k in bots:
            proposed[k].append(h.format_move(h.make_bot(k,42).move(game,0)))
    groups=sorted({p.get('pair',p.get('block')) for p in data})
    result={}
    for k,moves in proposed.items():
        hits=Counter()
        vals=[]
        for p,m in zip(data,moves,strict=True):
            want=p['call'] if 'call' in p else p['want_call']
            hits[p.get('pair',p.get('block'))]+=int(want==(m=='CALL'))
            vals.append(p['values'][m])
        result[k]=dict(correct=sum(hits.values()),sets=sum(hits[i]==len(data)//len(groups) for i in groups),
                       calls=moves.count('CALL'),value=sum(vals)/len(vals))
    return result


def main():
    for name,prep in [('history',h.prepare),('bounded',e.prepare)]:
        rows={r['prompt_key']:r for r in h.read(h.ROOT/'data'/(name+'.jsonl'))}
        stats=evaluate(prep(),rows)
        print(name,{k:(v['correct'],v['sets'],round(v['value'],4)) for k,v in stats.items()})
        target=e.RESULTS/(name+'_rules.json')
        if stats!=json.loads(target.read_text()):
            raise ValueError('Rule mismatch')


if __name__=='__main__':
    main()
