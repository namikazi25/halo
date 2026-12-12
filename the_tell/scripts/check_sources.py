"""Rebuild both original game arms and check the two new panels against the published archive."""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path
from urllib.request import urlopen

import eval_history as h

ARCHIVE=h.ROOT/'results/archive'
SOURCES=json.loads((h.ROOT/'results/history/sources.json').read_text())


def prompts(source_dir):
    groups=defaultdict(set)
    histories=set()
    ordered=set()
    deals=set()
    for name,spec in SOURCES['files'].items():
        if source_dir:
            raw=(source_dir/name).read_bytes()
        else:
            uri='https://huggingface.co/datasets/{}/resolve/{}/{}'.format(
                SOURCES['dataset'],SOURCES['revision'],name)
            with urlopen(uri,timeout=120) as response:
                raw=response.read()
        if hashlib.sha256(raw).hexdigest()!=spec['sha256']:
            raise ValueError('Source checksum '+name)
        for row in map(json.loads,raw.splitlines()):
            if 'seed' in row:
                hands=h.LiarsDice(row['seed']).hands
                deals.add(tuple(sorted(hands)))
                if name.endswith('_meta.jsonl'):
                    ordered.add(hands)
            msgs=row.get('messages') or row.get('prompt')
            if not msgs:
                continue
            group=('sft_' if name.startswith('stage1') else 'rl_')+(
                'train' if name.endswith('_train.jsonl') else 'val' if name.endswith('_val.jsonl') else 'raw')
            groups[group].add(h.digest(msgs[:2]))
            histories.add(tuple(line.split(': ',1)[1] for line in msgs[1]['content'].splitlines()
                        if line.startswith(('Opponent: BID','You: BID'))))
    if len(SOURCES['files'])!=15 or len(deals)!=6716:
        raise ValueError('Incomplete archive')
    return groups,histories,ordered,deals


def near(a,b):
    if len(a)==len(b):
        return sum(x!=y for x,y in zip(a,b))<=1
    if len(a)<len(b):
        a,b=b,a
    return len(a)==len(b)+1 and any(a[:i]+a[i+1:]==b for i in range(len(a)))


def audit(source_dir):
    groups,histories,ordered,deals=prompts(source_dir)
    all_keys=set.union(*groups.values())
    train=groups['sft_train']|groups['rl_train']
    result=dict(source_files=len(SOURCES['files']),distinct_source_prompts=len(all_keys),
        sft_train_val_shared=len(groups['sft_train']&groups['sft_val']),
        rl_train_val_shared=len(groups['rl_train']&groups['rl_val']),
        ordered_sft_deal_repeats=sum(h.LiarsDice(i).hands in ordered for i in range(30)))
    arms={}
    for arm in ('base','champion'):
        games=[r for r in h.read(ARCHIVE/'games.jsonl') if r['arm']==arm]
        by_id={(r['seed'],r['bot']):r for r in games}
        if len(games)!=150 or len(by_id)!=150:
            raise ValueError('Incomplete games')
        for r in games:
            g=h.LiarsDice(r['seed'])
            seen=[]
            for who,move in r['moves']:
                if g.turn!=who:
                    raise ValueError('Turn mismatch')
                if who==r['seat']:
                    seen.append(h.digest([dict(role='system',content=h.RULES_TEXT),dict(role='user',content=h.render(g,who))]))
                g.apply(h.parse(move))
            if r['forfeit']:
                if g.turn!=r['seat'] or g.over:
                    raise ValueError('Invalid forfeit')
                seen.append(h.digest([dict(role='system',content=h.RULES_TEXT),dict(role='user',content=h.render(g,g.turn))]))
                g.forfeit(g.turn)
            if seen!=r['keys'] or not g.over or (g.winner==r['seat'])!=r['win']:
                raise ValueError('Replay mismatch')
        arms[arm]=by_id
        keys=[k for r in games for k in r['keys']]
        result[arm]=dict(wins=sum(r['win'] for r in games),cut=sum(r['cut'] for r in games),
            forfeit=sum(r['forfeit'] for r in games),decisions=len(keys),distinct=len(set(keys)),
            sft_train_distinct=len(set(keys)&groups['sft_train']),
            games_with_sft_train=sum(bool(set(r['keys'])&groups['sft_train']) for r in games),
            games_with_any_train=sum(bool(set(r['keys'])&train) for r in games))
    if arms['base'].keys()!=arms['champion'].keys():
        raise ValueError('Unpaired games')
    paired=[]
    for k,a in arms['base'].items():
        b=arms['champion'][k]
        if a['seat']!=b['seat'] or a['keys'][0]!=b['keys'][0]:
            raise ValueError('Unmatched first position')
        paired.append((a,b))
    def totals(subset):
        return dict(n=len(subset),base_wins=sum(a['win'] for a,b in subset),
                    trained_wins=sum(b['win'] for a,b in subset))
    result['completed_both']=totals([(a,b) for a,b in paired if not a['forfeit'] and not b['forfeit']])
    result['base_timeout_pairs']=totals([(a,b) for a,b in paired if a['cut']])
    result['no_train_exact_both']=totals([(a,b) for a,b in paired if not set(a['keys']+b['keys'])&train])
    keys=set()
    for panel in ['history','bounded']:
        rows=h.read(h.ROOT/'data'/(panel+'.jsonl'))
        current={r['prompt_key'] for r in rows}
        seqs={tuple(r['bids']) for r in rows}
        overlaps=len(current&all_keys)
        neighbours=sum(any(near(seq,t) for t in histories) for seq in seqs)
        matches=sum(tuple(sorted((tuple(r['hand']),tuple(r['witness'][0])))) in deals for r in rows)
        old={v for r in paired for arm in r for v in arm['keys']}
        result[panel]=dict(n=len(rows),source_matches=overlaps,near_histories=neighbours,
                           witness_matches=matches,original_game_prompt_matches=len(old&current))
        if len(current)!=len(rows) or keys&current or overlaps or neighbours or matches:
            raise ValueError('Panel collision')
        keys.update(current)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-dir',type=Path,help='Optional full local dataset snapshot')
    result=audit(parser.parse_args().source_dir)
    print(json.dumps(result,indent=2))
    if result!=json.loads((ARCHIVE/'overlap.json').read_text()):
        raise ValueError('Audit mismatch')
