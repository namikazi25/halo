"""Check the scored public moves offline, without weights or private model reasoning."""
import json
from pathlib import Path

from eval_history import analyze, prepare, score

ROOT=Path(__file__).resolve().parents[1]
PATH=ROOT/'results/history'


def check():
    data=prepare()
    moves=json.loads((PATH/'moves.json').read_text())
    expected=json.loads((PATH/'summary.json').read_text())
    replies={}
    for arm in ('base','trained'):
        replies[arm]=[]
        for p,r in zip(data,moves[arm],strict=True):
            # Reconstruct only the parsed answer. Original token hashes and raw
            # generations are verified in the private run audit, not here.
            answer=dict(key=r['key'],text=r['move'] or '',tokens=r['tokens'],
                        cut_off=r['cut_off'],prompt_sha=p['key'])
            if score(p,answer)!=r:
                raise ValueError('Stored score mismatch')
            replies[arm].append(answer)
    result,_=analyze(data,replies)
    if result!=expected:
        raise ValueError('Summary mismatch')
    print('Replayed',len(data),'items per model. Perfect sets out of 36:',
          result['base']['complete'],result['trained']['complete'])
    print('Correct decisions:',result['base']['correct'],result['trained']['correct'])


if __name__=='__main__':
    check()
