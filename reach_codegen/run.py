# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Train and evaluate one configuration for one seed.

Steps:
  1. base training on the corpus (4,000 steps, batch 64, Adam 3e-3):
       statistic   cross-entropy on the token that came
       confirm     the token that came reaches 1; cost λ·f(w)·e elsewhere
       refute      3 tokens per position are asked (2 ∝ confirmation evidence, 1 uniform); the state
                   machine answers, and each ban is confirmed by the compiler before it is used
  2. fine-tuning (1,000 steps, Adam 1e-3; ``--finetune``):
       more    the corpus loss only (control)
       uonly   corpus loss + the model's own programs: each token drawn in proportion to the
               confirmation evidence; only refutations are learned from them (confirmation is
               never pushed down by generation, the statistic learns nothing from them). A
               finished program that fails is located (``--locate``) and the culprit refuted.
  3. evaluation: 500 programs per mode; valid = compiles; novel = not a copy of a training program.
       sample           draw from the statistic
       cu_else_nr       draw from the statistic within {confirmed}, else within {not refuted}
       cu_else_nr+fix   the same, and a program that fails is cut at the located token, that token
                        is banned there, and the rest is drawn again (at most 3 times)

``--nets one``: one network with the three outputs (109,476 parameters). ``--nets separate``: a
network for the statistic and another for confirmation and refutation (215,572). ``--nets one_wide``:
one network as large as the two together (d = 92, hidden 240; 216,022).

Usage: python -m reach_codegen.run --seed 1 --n 2000 [--nets separate] [--finetune uonly] [--locate tree]
"""
import argparse
import copy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from fsm_compiler_check import TOKENS, Checker, compiles_full
from typed_reach_nn import TinyTransformer, TypedHeads, typed_loss, pick_queries
from .corpus import corpus, MAXL, IX

V = len(TOKENS)
S0 = IX['<s>']
NEVER = torch.zeros(V, dtype=torch.bool)
NEVER[S0] = True


class Model(torch.nn.Module):
    """Statistic, confirmation and refutation from one body (``separate=False``) or two."""

    def __init__(self, separate, wide=False):
        super().__init__()
        self.separate = separate
        d, hidden = (92, 240) if wide else (64, 171)                  # wide: one network with as many parameters as two
        self.body, self.head = TinyTransformer(V, MAXL + 2, d=d, hidden=hidden), TypedHeads(d, V)
        if separate:
            self.body_s, self.head_s = TinyTransformer(V, MAXL + 2), torch.nn.Linear(64, V)

    def forward(self, x):
        logits, ec, er = self.head(self.body(x))
        if self.separate:
            logits = self.head_s(self.body_s(x))
        return logits, ec, er


def ids(prefixes):
    """Left-aligned ids with <s>, and the index of the last position of each prefix."""
    x = torch.zeros(len(prefixes), max(len(p) for p in prefixes) + 1, dtype=torch.long)
    for j, p in enumerate(prefixes):
        x[j, :len(p) + 1] = torch.tensor([S0] + [IX[t] for t in p])
    return x, torch.tensor([len(p) for p in prefixes])


def at_last(model, prefixes):
    x, last = ids(prefixes)
    ar = torch.arange(len(prefixes))
    return tuple(t[ar, last] for t in model(x))


class Trainer:
    def __init__(self, args, seed, n):
        self.args, self.ck = args, Checker()
        rng = np.random.default_rng(seed)
        self.tr = corpus(rng, n)
        self.train_set = {tuple(s) for s in self.tr}
        cnt = np.ones(V)
        for s in self.tr:
            for t in s:
                cnt[IX[t]] += 1
        cnt[S0] = cnt[1:].mean()
        self.freq = torch.tensor(cnt / cnt.mean(), dtype=torch.float32)
        self.allowed = [np.array([self.ck.allowed(s[:i]) for i in range(len(s))]) for s in self.tr]
        self.q = dict(asked=0, refuted=0, gen_tokens=0, gen_refuted=0, located=0)

    def confirm(self, prefixes, cand):
        """Keep only bans the compiler confirms (a wrong ban would close a path that exists)."""
        out = cand.clone()
        for i, j in cand.nonzero().tolist():
            if not self.ck.confirm_ban(prefixes[i], TOKENS[j]):
                out[i, j] = False
        return out

    def data_loss(self, model, rng, g, statistic=True):
        idx = rng.choice(len(self.tr), 64)
        seqs = [self.tr[i] for i in idx]
        L = max(len(s) for s in seqs)
        x = torch.zeros(64, L, dtype=torch.long)
        y = torch.full((64, L), -1)
        A = torch.zeros(64, L, V, dtype=torch.bool)
        prefixes = []
        for b, s in enumerate(seqs):
            t = torch.tensor([S0] + [IX[u] for u in s])
            x[b, :len(s)], y[b, :len(s)] = t[:-1], t[1:]
            A[b, :len(s)] = torch.tensor(self.allowed[idx[b]])
            prefixes += [s[:i] for i in range(len(s))]
        ok = y >= 0                                       # row-major order matches ``prefixes``
        logits, ec, er = (t[ok] for t in model(x))
        tgt = F.one_hot(y[ok], V).bool()
        with torch.no_grad():
            pick = pick_queries(ec, tgt, generator=g)
            refuted = self.confirm(prefixes, pick & ~A[ok])
            self.q['asked'] += int(pick.sum())
            self.q['refuted'] += int(refuted.sum())
        loss = typed_loss(logits, ec, er, tgt, refuted, pick & ~refuted, self.freq, statistic=not model.separate)
        if model.separate and statistic:
            loss = loss + F.cross_entropy(logits, y[ok])
        return loss

    def selfgen_loss(self, model, g):
        """uonly: draw programs ∝ confirmation evidence; learn refutations only."""
        model.eval()
        seqs = generate(model, 64, 'u', g)
        model.train()
        pre, chosen, extra = [], [], []
        locate = self.ck.locate_ctx if self.args.locate == 'tree' else self.ck.locate
        for s in seqs:
            st = len(pre)
            for i, t in enumerate(s):
                if t == '<stuck>':
                    break
                ok = self.ck.allowed(s[:i])[IX[t]] or not self.ck.confirm_ban(s[:i], t)
                pre.append(s[:i])
                chosen.append(IX[t])
                self.q['gen_tokens'] += 1
                self.q['gen_refuted'] += int(not ok)
                if t == 'EOS' and not ok:                 # the finished program fails: find the culprit
                    k = locate(s[:i + 1])
                    del pre[st + k + 1:], chosen[st + k + 1:]
                    extra.append((st + k, IX[s[k]]))
                    self.q['located'] += 1
                if not ok or t == 'EOS':
                    break
        _, ec, er = at_last(model, pre)
        with torch.no_grad():
            ch = F.one_hot(torch.tensor(chosen), V).bool()
            w = ec.detach() * ~ch + 1e-6 * ~ch
            w[:, S0] = 0
            pick = torch.zeros_like(ch)
            pick.scatter_(1, torch.multinomial(w, 2, generator=g), True)
            un = (~ch).float()
            un[:, S0] = 0
            pick.scatter_(1, torch.multinomial(un, 1, generator=g), True)
            pick |= ch
            a = torch.tensor(np.array([self.ck.allowed(p) for p in pre]))
            refuted = self.confirm(pre, pick & ~a)
            for j, t in extra:                            # confirmed by the compiler on the finished program
                refuted[j, t] = True
            passed = pick & ~refuted
        k5 = 5.0
        return ((-F.logsigmoid(k5 * (er - 1)) * refuted).sum(-1).mean()
                + (-F.logsigmoid(k5 * (0.5 - er)) * passed).sum(-1).mean())


@torch.no_grad()
def generate(model, B, mode, g, init=None, bans=None):
    """mode: 'sample' (statistic), 'cu_else_nr' (statistic within confirmed, else within not refuted),
    'u' (∝ confirmation evidence; used for fine-tuning)."""
    seqs = [list(p) for p in init] if init else [[] for _ in range(B)]
    done = [False] * len(seqs)
    for _ in range(MAXL):
        live = [i for i in range(len(seqs)) if not done[i]]
        if not live:
            break
        logits, ec, er = at_last(model, [seqs[i] for i in live])
        p = F.softmax(logits, -1)
        if mode == 'sample':
            w = p
        elif mode == 'u':
            w = ec.clone()
        else:
            conf = (ec >= 1) & ~NEVER
            w = torch.where(conf.any(-1, keepdim=True), p * conf, p * (er < 1))
        w[:, S0] = 0
        for j, i in enumerate(live):
            if bans:
                for t in bans[i].get(len(seqs[i]), ()):
                    w[j, t] = 0
            if w[j].sum() <= 0:
                done[i] = True
                seqs[i].append('<stuck>')
                continue
            t = TOKENS[int(torch.multinomial(w[j], 1, generator=g))]
            seqs[i].append(t)
            if t == 'EOS' or len(seqs[i]) >= MAXL:
                done[i] = True
    return seqs


def _valid(s):
    return s[-1] == 'EOS' and compiles_full(' '.join(s[:-1]))


def examples(seqs, trainer, k=30):
    """The first k generated programs, each with whether it compiles and whether it copies a training program."""
    return [dict(code=' '.join(t for t in s if t not in ('EOS', '<stuck>')), end=s[-1], valid=bool(_valid(s)),
                 copy=tuple(s) in trainer.train_set) for s in seqs[:k]]


def evaluate(model, trainer, seed):
    model.eval()
    g = torch.Generator().manual_seed(seed + 1)
    out = {}

    def count(seqs):
        c = dict(novel_ok=0, copy=0, stuck=0)
        for s in seqs:
            if _valid(s):
                c['copy' if tuple(s) in trainer.train_set else 'novel_ok'] += 1
            elif s[-1] == '<stuck>':
                c['stuck'] += 1
        c = {k: v / len(seqs) for k, v in c.items()}
        c['novel_valid'] = c['novel_ok'] / max(1 - c['copy'], 1e-9)
        return c
    for mode in ('sample', 'cu_else_nr'):
        seqs = generate(model, 500, mode, g)
        out[mode] = dict(count(seqs), examples=examples(seqs, trainer))
        if mode == 'cu_else_nr':
            locate = trainer.ck.locate_ctx if trainer.args.locate == 'tree' else trainer.ck.locate
            bans, retries = [dict() for _ in seqs], 0
            for _ in range(3):
                bad = [i for i, s in enumerate(seqs) if s[-1] == 'EOS' and not _valid(s)]
                if not bad:
                    break
                init = []
                for i in bad:
                    k = locate(seqs[i])
                    bans[i].setdefault(k, set()).add(IX[seqs[i][k]])
                    init.append(seqs[i][:k])
                retries += len(bad)
                for i, s in zip(bad, generate(model, 0, mode, g, init=init, bans=[bans[i] for i in bad])):
                    seqs[i] = s
            out['cu_else_nr+fix'] = dict(count(seqs), retries=retries / 500, examples=examples(seqs, trainer))
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--nets', choices=['one', 'one_wide', 'separate'], default='separate')
    ap.add_argument('--finetune', choices=['none', 'more', 'uonly'], default='uonly')
    ap.add_argument('--locate', choices=['tree', 'binary'], default='tree')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--ft_steps', type=int, default=1000)
    ap.add_argument('--out', default='runs')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    tr = Trainer(args, args.seed, args.n)
    model = Model(args.nets == 'separate', args.nets == 'one_wide')
    rng, g = np.random.default_rng(args.seed), torch.Generator().manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(args.steps):
        loss = tr.data_loss(model, rng, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    res = dict(vars(args), base=evaluate(model, tr, args.seed))
    if args.finetune != 'none':
        model = copy.deepcopy(model).train()
        opt = torch.optim.Adam(model.parameters(), 1e-3)
        brng, g2 = np.random.default_rng(args.seed + 7), torch.Generator().manual_seed(args.seed + 3)
        for _ in range(args.ft_steps):
            loss = tr.data_loss(model, brng, g2)
            if args.finetune == 'uonly':
                loss = loss + tr.selfgen_loss(model, g2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        res['finetuned'] = evaluate(model, tr, args.seed)
    res['queries'], res['checker'] = tr.q, tr.ck.stats
    os.makedirs(args.out, exist_ok=True)
    name = f'{args.nets}_{args.finetune}_{args.locate}_n{args.n}_s{args.seed}.json'
    json.dump(res, open(os.path.join(args.out, name), 'w'))
    print(json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
