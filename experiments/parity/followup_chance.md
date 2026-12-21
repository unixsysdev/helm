# Revision 2 • exploratory repair controls

After seeing the fixed-length, shuffled, warm and sparse-anchor conditions, test whether the large four-symbol improvement survives new training draws, starts, and trees. Run (4,4), (5,4) and (5,5) on six fresh draws, 24 new seeds (3000–3023), and new 16-leaf test trees. The synthetic one-hop prompts necessarily repeat across draws. Keep 256 total unique training pairs and 320 updates of 16 pairs. All controls use the same deeper training draws, initialization, and batches where applicable. These are exploratory controls.

* Fixed uses all original-length paths.
* Sparse repeats the previous K-pair intervention, with 64 warm-up updates.
* Broad replaces K(K−1) pairs with both operators for every unordered pair of unequal symbols. These short programs directly reveal every off-diagonal transition. Train 64 steps on them and 256 on the full mixed set.
* Wrong uses the same broad examples and schedule but applies the same nonzero cyclic shift to every one-hop target during both phases. This preserves the marginal and deliberately supplies contradictory evidence. It is not a neutral placebo.
* Mixed uses broad examples with uniform sampling throughout, without the 64-step warm-up.
* Long uses the broad schedule but repeats the first K(K−1) original-length pairs instead.
* One-edge uses the broad schedule with K(K−1) examples of eight leaves at the original maximum depth, where one root child is a leaf and the other a seven-leaf distractor. Switches select the leaf, then a swap with one distractor changes the answer. This distinguishes short active paths from two-leaf inputs.

Report full tables, including all misses, paired crossed intervals on the fixed new test set, item and strict scores and exact transition recovery. Differences are conditional on this discrete model, data and optimizer. A positive result is not size-free knowledge transfer. Record the first specific adversarial path breaking the selected four-cycle, if found, separately from fixed held-out scores. Search for paths that break each claimed learned cycle beyond its certified range. Report found counterexamples as existence results only.

## Short paths without direct operation labels

After the broad one-hop and one-edge conditions solved all observed cases, add a harder exploratory check. Keep the same held-out block, optimizer and 256 total pairs. Force the selected path in the first 128 pairs to use two edges, three edges, or equal numbers of both. Keep eight leaves and the original maximum depth. Each warm phase samples only from this bank for 64 updates, followed by 256 mixed updates. Include the same schedule with 128 original-length pairs as a control. No single operation or intermediate output is a training target. This checks how much of the effect depends on exposing the one-edge rule.
