# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Run: PYTHONPATH=<fsm-compiler-check>:<typed-reach-nn>:. python tests/test_reach_codegen.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from fsm_compiler_check import compiles_full   # noqa: E402
from reach_codegen.corpus import corpus   # noqa: E402
from reach_codegen.run import Model, generate   # noqa: E402


def test_corpus_compiles():
    for s in corpus(np.random.default_rng(0), 200):
        assert s[-1] == 'EOS' and compiles_full(' '.join(s[:-1]))


def test_generate_modes():
    torch.manual_seed(0)
    for sep in (False, True):
        m = Model(sep).eval()
        g = torch.Generator().manual_seed(0)
        for mode in ('sample', 'cu_else_nr', 'u'):
            seqs = generate(m, 4, mode, g)
            assert len(seqs) == 4 and all(s and s[-1] in ('EOS', '<stuck>') or len(s) == 40 for s in seqs)
            assert all('<s>' not in s for s in seqs)


def test_bans_respected():
    torch.manual_seed(0)
    m = Model(False).eval()
    g = torch.Generator().manual_seed(0)
    seqs = generate(m, 0, 'sample', g, init=[['x']], bans=[{1: set(range(1, 26)) - {15}}])   # only '=' left at position 1
    assert seqs[0][1] == '='


if __name__ == '__main__':
    fs = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in fs:
        f()
        print('ok', f.__name__)
    print(f'{len(fs)}/{len(fs)} passed')
