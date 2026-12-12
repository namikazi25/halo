"""Run one paired measurement with the same scoring and generation code as the full test."""
import argparse
from pathlib import Path
import tempfile
import json

import eval_bounded as e


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    out=Path(tempfile.mkdtemp(prefix='tell-eval-'))
    result=e.evaluate(e.prepare(),out,512,[args.seed])
    e.h.write(out/'summary.json',result)
    print('One paired measurement',out,json.dumps(result,indent=2))


if __name__=='__main__':
    main()
