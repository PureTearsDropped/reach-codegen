# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Training programs: one line of Python over the 26 tokens of fsm-compiler-check, drawn from a
small grammar (assignments and expressions, one-line if / while, def f(...): return ...).
Names are used unevenly (z is rare, 2 %). Only programs that compile are kept."""
import numpy as np
from fsm_compiler_check import TOKENS, compiles_full

NAMES = ['x', 'y', 'f', 'z']
NP = np.array([.4, .35, .23, .02])
MAXL = 40
IX = {t: i for i, t in enumerate(TOKENS)}


def _name(rng):
    return [NAMES[rng.choice(4, p=NP)]]


def _term(rng, d):
    r = rng.random()
    if d >= 3 or r < .45:
        return _name(rng) if rng.random() < .65 else [str(rng.integers(2))]
    if r < .58:
        return ['('] + _expr(rng, d + 1) + [')']
    if r < .70:
        return ['['] + _args(rng, d + 1) + [']']
    if r < .90:
        return _name(rng) + ['('] + _args(rng, d + 1) + [')']
    return ['not'] + _term(rng, d + 1)


def _args(rng, d):
    out = []
    for i in range(rng.choice(3, p=[.2, .5, .3])):
        out += ([','] if i else []) + _expr(rng, d)
    return out


def _expr(rng, d=0):
    out = _term(rng, d)
    while rng.random() < .35:
        out += [['+', '*', '=='][rng.integers(3)]] + _term(rng, d)
    if d == 0 and rng.random() < .06:
        out += ['if'] + _term(rng, d + 1) + ['else'] + _term(rng, d + 1)
    return out


def _simple(rng):
    return _name(rng) + ['='] + _expr(rng) if rng.random() < .6 else _expr(rng)


def _simples(rng, loop=False):
    out = []
    for i in range(1 + (rng.random() < .3)):
        out += ([';'] if i else []) + (['break'] if loop and rng.random() < .3 else _simple(rng))
    return out


def _program(rng):
    r = rng.random()
    if r < .55:
        s = _simples(rng)
    elif r < .70:
        s = ['if'] + _expr(rng) + [':'] + _simples(rng)
    elif r < .82:
        s = ['while'] + _expr(rng) + [':'] + _simples(rng, loop=True)
    else:
        ps = list(rng.permutation(['x', 'y', 'z'])[:rng.integers(1, 3)])
        s = ['def', 'f', '('] + sum((([','] if i else []) + [str(p)] for i, p in enumerate(ps)), []) \
            + [')', ':', 'return'] + _expr(rng)
    return s + ['EOS'] if len(s) < MAXL else None


def corpus(rng, n):
    """n programs (token lists ending with 'EOS')."""
    out = []
    while len(out) < n:
        s = _program(rng)
        if s and compiles_full(' '.join(s[:-1])):
            out.append(s)
    return out
