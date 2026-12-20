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
