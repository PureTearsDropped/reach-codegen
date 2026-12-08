# Methods, by name

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

Short names used in the README and in the result files, with what each does.

## Outputs (per token, from typed-reach-nn)

| name | meaning |
| --- | --- |
| `s` statistic | softmax probability p ∈ [0, 1), the probability itself; only ranks choices |
| `c` confirmation | evidence that the token may come; `c = 1` (reached) = confirmed, below 1 = undecided |
| `r` refutation | evidence that the token may not come; `r = −1` (reached) = refuted, above −1 = undecided |
| conflict | both reached for one token (rare; 0.006 % of slots) |

## Generation modes

| name | rule at each position |
| --- | --- |
| `sample` | draw from the statistic alone |
| confirmed only (`∩u`) | draw from the statistic within {c = 1}; stuck if the set is empty |
| not refuted only (`∖r`) | draw from the statistic within {r > −1} |
| `cu_else_nr` (confirmed, else not refuted; `∩u else ∖r`) | within {c = 1} if it is not empty, else within {r > −1} |
| conflicts excluded (`∩u∖r`) | as above, but tokens both confirmed and refuted are not candidates |
| conflicts to the compiler (`∩u?c`) | as above, but the compiler decides tokens both confirmed and refuted |
| `+fix` (repair) | after `cu_else_nr`: if the finished program fails, cut it at the located culprit, ban that token there, draw the rest again; at most 3 times |
| backtrack | on a dead end (no candidate), step back one token or to the last open bracket (made no difference; dead ends are rare) |

## Networks

| name | what |
| --- | --- |
| `separate` | one network for the statistic + one for confirmation and refutation (twice the parameters) |
| `one` | one network with all three outputs |
| `one_wide` | one network as large as the two of `separate` together |
| per person | a statistic network per person + shared confirmation/refutation (style kept) |
| split11 | feed-forward with positive and negative halves in [0, 1) and weights in (−1, 1) |

## Fine-tuning after base training (1,000 steps)

Every variant also keeps the corpus loss. "Own programs" = programs the model generates; from them
only refutations are learned (the chosen token and 3 more tokens are asked; the state machine
answers and the compiler confirms each ban; a failed finished program adds its located culprit).

| name | how own programs are drawn | also |
| --- | --- | --- |
| `more` | — (corpus only, control) | |
| `selfgen` | statistic within not refuted | |
| `mix` | per position 1/3 each: statistic / uniform over confirmed / uniform over not refuted | |
| `UDOWN=0` | (with `mix`) | refuted tokens' confirmation is not pushed down by generation |
| `DETACH` | (with `mix`) | only the output layer learns from own programs |
| `QSEL=undec` | (with `mix`) | asked tokens are taken from the undecided ones |
| `uonly` | in proportion to the confirmation evidence | confirmation not pushed down |
| `eps` | 90 % as `uonly`, 10 % uniform over all tokens | |
| `epsu` | as `eps` | positions chosen by confirmation in compiled programs are confirmed (dropped: compiling does not confirm meaning) |

## Locating the culprit of a failed program

| name | how |
| --- | --- |
| `binary` | binary search with the compiler for the first prefix that cannot be continued; errors visible only at the end are placed at EOS |
| `tree` | syntax errors as `binary`; an error visible only at the end (return outside a function, repeated names ...) is placed at the token where the state machine saw it become certain, if the compiler's error offset lies at or before it |

## Measures

| name | meaning |
| --- | --- |
| novel valid | among generated programs that are not copies of a training program, the share that compiles |
| copy | share of generated programs identical to a training program |
| mean / worst | over 8 seeds |
