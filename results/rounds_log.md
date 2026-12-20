# Improvement rounds log

## Round 0 (baseline)
Combined score (mean exp. discounted success): oracle 0.469, ranked 0.303,
ranked+reassess 0.300, beam 0.263, greedy 0.163. Reference for round 1: `ranked`
(RankedSearch top_k=3, store_max=40, no reassessment, 150 calls/decision).
Reassessment currently gives no gain. Agents time out (wander) often under
noise: e.g. grid-0.8 ranked timeouts 64/150.

## Round 1
Proposals (paired gain over `ranked`, full eval on worlds 0..):
- a, expectimax backup of the explored tree to pick the root action, search past first goal: +0.059 ± 0.008 (copy /root/rounds/r1_a). Combines with others.
- b, counted estimate cache + transposition pruning + goal_on_top (stop when a goal path tops the list): +0.128 ± 0.009 (copy /root/rounds/r1_b). Resampling to verify gave nothing: per-state bias can't be averaged away.
- c, memo of backed-up PoS for real states already decided in, treated as leaves (LRTA*-style), kills dithering: +0.047 ± 0.006 (copy /root/rounds/r1_c). Re-rooting the old tree hurt.
Chosen: b (largest, improves every benchmark). Held-out check on worlds 1000..: +0.133 ± 0.010, score 0.422 vs 0.289.
New reference for round 2: `counted` = CountedSearch(verify_n=1, final_reserve=0, goal_on_top=True, top_k=3, store_max=40, reassess_every=10**9). Combined score on worlds 0..: 0.430.
Untried combos: a or c on top of b.

## Round 2 (reference `counted`, score 0.430 on worlds 0..)
- a, graph expectimax backup over the explored state graph to choose the root action (/root/rounds/r2_a): +0.021 ± 0.003 full.
- b, frontier-only estimates with a blend weight w (/root/rounds/r2_b): at w=0 it is the same backup, +0.021 ± 0.003. Sweep: w=0.3 -0.131, w=0.6 -0.233. Lesson: trust the estimator only at the frontier; back up through the model's exact probabilities inside. A Gaussian posterior per state and evidence-weighted memory gave nothing.
- c, memo of backed-up PoS for visited real states as free leaves (/root/rounds/r2_c): +0.007 ± 0.003 full, +0.018 ± 0.005 held-out. keep_cache across decisions: -0.063 (stale far-away bias).
Chosen: a (b is the same idea; a has cycle-safe convergence). Held-out: +0.036 ± 0.005, score 0.458 vs 0.422.
New reference for round 3: `counted+backup` (BackupCountedSearch in bench/agents.py).
Untried: memo (c) on top of backup; backup used during selection, not only for the final choice.

## Round 3 (reference `counted+backup`, 0.451 on worlds 0.., 0.458 held-out)
- a, backup-driven selection (AO*-style): expand the open tips of the backed-up greedy plan, scored reach x V; widen to other plans, then whole graph, so the budget is used (/root/rounds/r3_a): +0.010 ± 0.002 full; held-out +0.007 ± 0.001 (0.465 vs 0.458). Uses ~127 of 150 calls (reference ~54). ~4x CPU per decision.
- b, collapse hypothesis (unknown-tagged) branches into one chance node (/root/rounds/r3_b): +0.003 ± 0.002, no clear change. Guesses barely fire in closed loop. Headroom on unknown-related decisions is small; needless looks are the main residual there.
- c, carried memo of backed-up root values (/root/rounds/r3_c): no gain; raw backed-up max is optimistic and increases dithering; any carried value must be pessimistic.
Chosen: a. New reference `backup-select` (SelectBackupAgent in bench/agents.py).
Headroom note: oracle scores 0.469 on worlds 0.., backup-select 0.461. Remaining regret at high noise is mostly deaths (risky moves misjudged), not dithering.

## Round 4 (reference `backup-select`) — no improvement
- a, pessimistic (LCB) frontier values (/root/rounds/r4_a): about 0 (+0.001 ± 0.001 at best). Diagnostic: the chosen action is not overestimated; the oracle's best action is underestimated (-0.072). Pessimism helps a little at high noise, hurts at low noise.
- b, decision-focused re-estimation of the leaves the top-2 choice hinges on (/root/rounds/r4_b): all variants <= 0. Diagnostic: with exact leaves on the same explored graph regret is 0; with bias only (infinite resampling) it is no better. The residual is per-state bias, not noise, so resampling can't help.
- c, softmax backup (/root/rounds/r4_c): nets ~0 (helps at 0.8, hurts at 0.3/0.5). Sticky plan: ~0, dithering already solved. Budget sensitivity: 400 calls instead of 150 gives +0.020 ± 0.004 on grid-0.8, so what each call buys (expansion) still matters.
Rounds without improvement: 1.

## Round 5 (reference `backup-select`) — no score improvement
- a, lazy bounded expansion (/root/rounds/r5_a): +0.000 ± 0.001 quick. Expansion is already cheap (~1.27 new calls per expansion); budget binds in only ~half of decisions; 43% of widen-all expansions happen after the root choice is provably decided (exact LB/UB).
- b, selection-debiased frontier values (/root/rounds/r5_b): <= 0. Diagnostic: search sorts the estimator's errors (frontier leaves -0.61 log-odds at noise 0.8, interior ~0). In 89% of mistakes the best action's branch was expanded; its low-biased leaves stay low because r*V never picks them.
- c, simplification (/root/rounds/r5_c): `graph` = GraphSearch, one 191-line module, same decisions as backup-select (paired 0.000 ± 0.000 on the full eval; on new worlds 2000.. -0.002 ± 0.003 at 0.8, 0 at 0.5), about 3x less CPU. Removable at no cost: ranked list, guesses/collapses/reassessment, verify/final race, goal_on_top, separate transposition pruning. Not removable: widening (-0.016), plan focus, middle widening tier (-0.0015).
Adopted c as the reference implementation (`graph`), counted as a round without score improvement. Rounds without improvement: 2.

## Round 6 (reference `graph`) — no improvement
- a, decision-flip (value-of-information) tip selection (experiments/flip_search.py): +0.003 ± 0.001 full on worlds 0.. (sigma tuned there); held-out full on worlds 1000..: +0.002 ± 0.001, no clear change. Not adopted.
- b, exact lower/upper bounds on root actions (experiments/bounds_search.py): same score (+0.000), 15-45% fewer value calls, ~7% less CPU. Not a score gain; worth using where calls are expensive.
- c, rival planner families (/root/rounds/r6_c): UCT with mean backup -0.070 (worse); MaxUCT -0.000 and RTDP +0.002 (ties) with fewer calls but 3-7x CPU. The backup rule matters, the selection rule barely does.
Rounds without improvement: 3 (rounds 4, 5, 6). Stopped.
