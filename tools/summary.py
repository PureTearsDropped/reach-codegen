# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Mean / worst over seeds of novel-valid rates. Usage: python tools/summary.py runs"""
import collections
import glob
import json
import os
import sys

import numpy as np

groups = collections.defaultdict(list)
for f in glob.glob(os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'runs', '*.json')):
    r = json.load(open(f))
    groups[(r['nets'], r['finetune'], r['locate'], r['n'])].append(r)
print('| nets | fine-tune | locate | programs | seeds | stage | sample | confirmed else not refuted | + repair | copies |')
print('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
for k in sorted(groups):
    rs = groups[k]
    for stage in ('base', 'finetuned'):
        if stage not in rs[0]:
            continue

        def mw(mode, key='novel_valid'):
            v = [r[stage][mode][key] for r in rs]
            return f'{100 * np.mean(v):.1f} / {100 * min(v):.1f} %'
        cp = np.mean([r[stage]['cu_else_nr']['copy'] for r in rs])
        print(f'| {k[0]} | {k[1]} | {k[2]} | {k[3]:,} | {len(rs)} | {stage} | {mw("sample")} | {mw("cu_else_nr")} | '
              f'{mw("cu_else_nr+fix")} | {100 * cp:.0f} % |')
