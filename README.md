# reach-codegen

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24968315.svg)](https://doi.org/10.5281/zenodo.24968315)

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

A small code-generation model that combines
[typed-reach-nn](https://github.com/PureTearsDropped/typed-reach-nn) (outputs typed as
refutation [−1, 0), confirmation (0, 1], statistic [0, 1); weights in (−1, 1)) with
[fsm-compiler-check](https://github.com/PureTearsDropped/fsm-compiler-check) (a state machine in
the middle, the compiler at the end). The language is one line of Python over 26 tokens.

## What each part learns from

| signal | source | certainty |
| --- | --- | --- |
| statistic | training programs | — (ranks choices only) |
| confirmation | training programs (the token came) | attested by data |
| refutation | checker: state-machine ban confirmed by the compiler; the culprit of a failed program | certain "no" |

Programs the model generates itself are used **only for refutations**. A program that compiles is
correct as syntax, not as meaning, so it never confirms anything; confirmation and the statistic
come from data only.

## Generation

At each position: candidates are the confirmed tokens (`c = 1`); if there are none, the tokens not
refuted (`r > −1`); the statistic draws among them. If the finished program fails, the culprit is
located (binary search with the compiler for syntax errors; the state machine's late mark checked
against the compiler's error offset for errors visible only at the end), that token is banned at
that position, and the rest is drawn again (at most 3 times).

## Configuration in this repository

The default is the combination that looked most promising in earlier experiments (below), not
tested together before:

- `--nets separate`: one network for the statistic, another for confirmation and refutation;
- `--finetune uonly`: after base training, 1,000 steps on the model's own programs drawn in
  proportion to the confirmation evidence, learning refutations only (confirmation is never pushed
  down by generation);
- `--locate tree`: context errors are placed at their cause, not at the end.

```
pip install torch numpy
# typed-reach-nn needs range-maps >= 1.5.0 (https://github.com/PureTearsDropped/range-maps)
export PYTHONPATH=path/to/fsm-compiler-check:path/to/typed-reach-nn:path/to/range-maps
python -m reach_codegen.run --seed 1 --n 2000                 # defaults: separate, uonly, tree
python -m reach_codegen.run --seed 1 --n 2000 --nets one       # one network with three outputs
python tools/summary.py runs
```

## Results

8 seeds each, mean / worst seed. *sample* = draw from the statistic alone; *confirmed else not
refuted* = the generation rule above; *+ repair* = the same with the located token banned and the
rest drawn again. Percentages are the share of novel programs (not copies of a training program)
that compile; *copies* = share of generated programs that are copies. 500 programs per seed and
mode. Fine-tuning is `uonly` and culprits are located with `tree` in every row.

| networks | training programs | stage | sample | confirmed else not refuted | + repair | copies |
| --- | --- | --- | --- | --- | --- | --- |
| separate | 2,000 | base | 62.3 / 59.0 % | 93.2 / 85.3 % | 94.7 / 88.8 % | 48 % |
| separate | 2,000 | fine-tuned | 64.4 / 51.2 % | 97.4 / 94.9 % | 97.8 / 95.7 % | 75 % |
| separate | 20,000 | base | 93.6 / 91.2 % | 98.2 / 95.1 % | 98.8 / 97.2 % | 34 % |
| separate | 20,000 | fine-tuned | 97.4 / 96.3 % | **99.4 / 98.0 %** | **99.7 / 98.8 %** | 36 % |
| one | 2,000 | base | 86.9 / 76.5 % | 90.7 / 82.1 % | 94.3 / 89.2 % | 31 % |
| one | 2,000 | fine-tuned | 94.5 / 91.7 % | 96.6 / 94.1 % | 97.7 / 96.4 % | 45 % |
| one | 20,000 | base | 93.2 / 88.0 % | 96.1 / 93.8 % | 99.0 / 97.9 % | 35 % |
| one | 20,000 | fine-tuned | 96.1 / 94.9 % | 97.7 / 95.9 % | 99.3 / 98.2 % | 35 % |
| one_wide | 2,000 | base | 88.4 / 80.6 % | 90.8 / 86.5 % | 94.4 / 90.2 % | 40 % |
| one_wide | 2,000 | fine-tuned | 94.8 / 91.7 % | **98.2 / 96.6 %** | **98.8 / 97.3 %** | 71 % |
| one_wide | 20,000 | base | 92.8 / 87.4 % | 95.9 / 93.4 % | 98.4 / 97.8 % | 35 % |
| one_wide | 20,000 | fine-tuned | 96.1 / 94.7 % | 97.7 / 96.2 % | 99.6 / 99.1 % | 36 % |

Parameters: `one` 109,476 (one network, d = 64, hidden 171, three outputs); `separate` 215,572
(two networks of that size, about twice `one`); `one_wide` 216,022 (one network, d = 92,
hidden 240, about the same as `separate`). So `separate` vs `one_wide` compares at equal size,
and `one` has about half the weights of the other two. In `separate` the statistic output of the
confirmation/refutation network is not used (the statistic comes from the other network); its
weights are counted above.

What the table shows, and no more:

- With 2,000 programs, the separate statistic network alone (*sample*) is weak (62–64 %); the
  generation rule lifts it to 93–97 %. With 20,000 programs the statistic alone reaches 93–97 %.
- With 2,000 programs, `one_wide` fine-tuned has the best worst seed; with 20,000, `separate`
  fine-tuned is best on the generation rule. The differences between the three at 20,000 programs
  are 1–2 points.
- Fine-tuning on 2,000 programs raises the share of copies (to 71–75 % for `separate` and
  `one_wide`); with 20,000 programs it stays at 35–36 %.
- The default in this repository (`separate`) was chosen from the earlier experiments; at 2,000
  programs a single network of the same size is as good or better.

Limits: the language is tiny (one line, 26 tokens); "valid" means it compiles, not that it means
anything; *+ repair* uses the compiler during generation.

Generated programs (`separate`, 20,000, fine-tuned, seed 1, confirmed else not refuted + repair;
new = not in the training data):

```
[ ] == [ ]                                              new, compiles
if ( y ( x ( 1 * 1 + 1 ) ) ) : 1 + x ; ( [ [ y ] ] )    new, compiles
while y if 0 else x ( x ( x , 1 * 1 ) , ( x ) ) : break new, compiles
while [ y ] == [ x ( y ( 0 , 0 ) , f ) ] : y            new, compiles
def f ( x , y ) : return [ ]                            copy
```

Kinds of failure seen in the saved examples (all configurations): a repeated parameter name
(`def f ( y , y ) : return x`, a context error the compiler reports only at the end), a missing
bracket (`def f y : return f`, mostly when drawing from the statistic alone), and programs cut off
at the length limit (`... ; x = y +`).

```
python tools/summary.py runs      # prints the table from runs/*.json
```

## Earlier experiments (overview)

The method names are explained in [docs/methods.md](docs/methods.md).

Measured with research code before this repository (same language and checker; 8 seeds, mean /
worst; *novel valid* = share of generated programs that compile, among those that are not copies
of a training program; 2,000 training programs unless noted).

**Readout**

| method | result | verdict |
| --- | --- | --- |
| statistic only (softmax, draw) | 63.9 % | baseline |
| uniform over the confirmed set | does not stop (possibility without choice) | ✗ alone |
| statistic, restricted to the confirmed set | 91.3 % (20,000 programs: 95.2 → 99.1 %) | ◎ |
| confirmed, else not refuted (two outputs) | 93.1 / 86.9 % (20,000: 98.8 / 97.4 %), no dead ends | ◎ |
| not refuted only | 85.6 % | ✗ "not refuted" ≠ "may come" |
| no statistic trained (one network): draw ∝ confirmation evidence / uniform, within the confirmed set | 43.5 / 38.4 % and 38.7 / 31.2 % (40–47 % run to the length limit; with the statistic trained, 90.1 / 82.7 %) | ✗ does not stop |
| bracket language, transformer FFN variants | positive/negative halves in [0, 1) + weights (−1, 1) fewest misses and false allows | ◎ |

**Networks**

| method | 2,000 | 20,000 |
| --- | --- | --- |
| separate (statistic net + confirmation/refutation net) | 92.9 / 85.1 % | 98.4 / 96.1 % |
| separate + more corpus steps | 96.8 / 93.7 % | 99.0 / 98.0 % |
| separate + refutations from own generation | 96.0 / 93.9 % | **99.3 / 98.8 %** |
| one network, three outputs | 90.1 / 87.2 % | 95.9 / 92.9 % |
| one network + refutations from own generation | 94.9 / 91.4 % | 97.6 / 95.7 % |
| per-person statistic + shared confirmation/refutation | 93–95 % (own c/r only: 90–92 %), style kept | — |

**Fine-tuning on own generation (one network, 2,000)**

| method | confirmed else not refuted | + repair |
| --- | --- | --- |
| mixed draws (statistic / uniform confirmed / uniform not refuted) | 93.4 / 91.8 % | — |
| mixed, confirmation not pushed down by generation | 95.2 / 90.7 % | — |
| mixed, body frozen | 84.1 / 75.5 % (statistic drops; cause unknown) | — |
| **draw ∝ confirmation, learn refutations only (uonly)** | **96.1 / 93.9 %** | **97.2 / 95.6 %** |
| 90 % ∝ confirmation + 10 % uniform random | 93.0 / 89.6 % | 94.7 / 91.9 % |
| the same, culprit of context errors located at its cause | 94.0 / 92.2 % | 95.9 / 94.6 % |
| the same + confirming compiled programs drawn by confirmation | 94.4 / 90.5 % | 97.0 / 94.8 % (dropped: compiling does not confirm meaning) |

**Checker** (see fsm-compiler-check): state machine = compiler on all tested prefixes; wrong bans
used as refutations: 0; compiler calls 0.2–0.4 per position (25 when asking the compiler about
every token). **Generation**: repairing at the located token adds 1–3 points and raises the worst
seed; backtracking on dead ends changes nothing (dead ends are rare); tokens both confirmed and
refuted are 0.006 % of slots and the compiler refused all of them.

## Principles

- Refutation only from a checker's certain answer (a state-machine ban counts only after the
  compiler confirms it). A wrong ban is costly, a wrong pass is cheap.
- Confirmation and statistic from data (or, later, from proofs). From the model's own generation
  only refutations; tokens chosen at random are never confirmed.
- Compiles = syntax; runs = does not crash. Correctness of meaning comes only from outside (data,
  specification, proof).

## Citation

See [CITATION.cff](CITATION.cff). DOI for 1.0.0: [10.5281/zenodo.24968315](https://doi.org/10.5281/zenodo.24968315).

## License

0BSD.
