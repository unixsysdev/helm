# Competing Computations · HELM 04

Curvature Lab · [sinorom.ro](https://sinorom.ro/) · 21 December 2026

This is a new experiment motivated by a retrospective finding in [Failure Forecast](https://github.com/unixsysdev/helm/tree/4e78fc0cc6bd8ba8983594187855f5c9132abc1b/experiments/forecast). On 80 of 96 unequal-depth Qwen4 copy programs in the repair set the two queries got the same top digit. On 77 of these the model chose the shorter chain's digit. The earlier observation is exploratory. We freeze this design, materials and analysis rules before fresh responses, without independent preregistration.

## Primary test

Does an irrelevant one-step path draw the answer toward its digit? For each program generate three interleaved chains with different starting digits, each first assigned a literal then copied five times. Ask only for the endpoint of T. In liveX, the final assignment in rival X reads its root instead of its preceding variable. In liveY the analogous substitution is in rival Y. Neither changes any value, the order of lines, the name or value of the requested variable, or any assignment in its ancestry. The baseline uses no shortcut. All four digits 0 through 3 are allowed. The fourth digit is absent from the copy source.

Use the archived Qwen4 checkpoint and the largest of the four digit logits at the next output position. Let b(z) be +1 if the chosen digit on prompt z is X’s digit, −1 for Y’s digit, zero otherwise. The primary statistic is the average of (b(liveX) − b(liveY))/2. Equivalently, pool both variants and subtract the frequency of choosing the ordinary rival from that of choosing the shortcut rival. This tests directional attraction, not necessarily a change in correctness. Declare positive evidence only if the point estimate is at least +10 percentage points and the paired 95% interval lies wholly above zero. Separately report target accuracy versus baseline and do not claim harm unless its difference has a negative upper bound.

Cross all 24 ordered triples of distinct digits with six terminal orders. Randomize distinct names, the intermediate schedule and the counterbalanced initial order. Mirror each layout by exchanging X and Y digits, keeping T fixed. Keep all variants and both mirrors together for 10,000 resamples of the 144 independent design blocks with replacement, seed 422610. Use percentile intervals, fixed models and no exclusions. Average the two mirrors before resampling. They are repeated measurements, not additional independent programs. Descriptive analyses have no multiplicity correction.

## Falsification and secondary checks

* In deadX, the fourth update reads the root and the fifth reads update three. The shortcut is now unused. This reuses exactly the liveX token histogram, including the repeated name. Check equality in each tokenizer. Mirror for Y. Compare the live and dead attraction estimates with a paired interval. A comparable effect on dead shortcuts weakens a specific endpoint interpretation. The comparison still changes position of the name and local syntax. Do not equate it with a pure abstract depth effect.
* In nearX, update four jumps to the root and five reads four, for two live steps. In noteX, add the root name only in a Python comment immediately before printing. Mirror for Y. The note condition adds tokens. Also compare the reference slice consisting only of T.
* For liveX and liveY, query each of the three terminals separately. Check the shortcut's own retrieval against the ordinary rival. Score a frozen query contrast by subtracting the mean logit vector across the three queries from each vector before taking its best digit. Report overall and T-only accuracy compared with direct scores. This uses three answers for one fixed body. Also score equal-answer controls, where differential readout may hurt. These are exploratory tests, not training.
* Repeat on 72 mirrored layouts that apply 3 − x at each terminal instead of copying there. Use all triples, balanced terminal order and fresh names. A further 48 copy layouts have three equal digits. Score correctness only for that control. Keep the two sets separate. Repeat on Qwen3 0.6B as a descriptive comparison. Record unrestricted top-token agreement. Fixed right-padded batches of eight on Qwen4 and 24 on Qwen3 sorted by token length.
* On Qwen3 copy layouts, swap the four previously selected attention-head outputs at the final prompt position between liveX and liveY queries about T. Compare the shift in shortcut-versus-ordinary logit margin with the four fixed layer-matched control heads from the old study. Neither the head selection nor this comparison describes the internals of Qwen4. Any further analyses are exploratory.

The design is limited to generated side-effect-free assignments and one output digit. No inference to arbitrary software, free-form generation or a universal mechanism is intended.

### Tokenizer preflight amendment

Before any model forward pass, the token check in 1bed82c aborted. In the reflection control a name could merge with a preceding equals sign or minus sign. We spaced both operators in reflection programs only. Identifiers, layouts, digits, operations, contrasts, sampling and the primary copy inputs are unchanged. Both tokenizers must still pass the histogram check. The initial freeze remains in Git history.
