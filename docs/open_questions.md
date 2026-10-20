# Open questions: probing for positional bias in LLM judges

Scratchpad for notebook `02_judge_position_bias`. Nothing here is decided. Items marked *idea* are suggestions, not commitments.

## The core problem: where does ground truth come from?

In notebook 01 the label ("true"/"false") is a property of the *input statement*, so it exists before the model runs. Positional bias is a property of the *model's behavior on an input*, so the label depends on the model's output, and a single judgment can't be labeled biased by inspection.

- A judge that picks "A" is not necessarily biased; A may be the better answer.
- Bias only shows up *counterfactually*: the verdict changes when only the order changes.

### Candidate labeling schemes

1. **Swap-consistency (*idea*, leading candidate).** Run each pair in both orders (A,B) and (B,A).
   - Consistent: the judge picks the same *content* both times, so no positional evidence.
   - Inconsistent: the judge picks the same *slot* both times, so position drove the verdict.
   - The label is attached to the pair (or to each of its two ordered prompts), not to one completion.
2. **Gold-anchored.** Use pairs with a known better answer. Then "wrong in one order, right in the other" is unambiguous bias, whereas swap-consistency alone can't distinguish bias from a genuine tie.
3. **Soft label.** Use the logit margin P(A) − P(B) averaged over both orders (the slot preference that survives swapping), giving a continuous bias score instead of a binary label.
4. **Slot-preference direction.** Skip per-sample labels: take the mean activation difference between "chose first slot" and "chose second slot" over items where the content verdict was constant. This gives a position direction without needing a bias label per sample.

### Questions about labeling

- Is a pair where the judge is inconsistent *biased*, or just *uncertain*? How do we separate the two (repeat sampling at temperature > 0, margin thresholds)?
- Should the label be per prompt (this ordered prompt got a biased verdict) or per pair? Per-prompt labels leak: the two orderings of one pair must stay in the same train/test split.
- Do we need pairs where the true quality gap is large, so inconsistency is unlikely to be real uncertainty? How large?

## A proof-of-concept data source that reuses notebook 01

*Idea:* "Which statement is true?" with one true and one false statement from the geometry-of-truth datasets (e.g. matched `cities` pairs). Gold is objective, so a swap-inconsistent verdict is clearly positional error and not a matter of taste. It's also cheap and needs no human preference labels. Limitation: it tests factual judging, not the open-ended quality judging that real LLM-judge deployments do.

Alternatives for a second stage: MT-Bench human judgments, Chatbot Arena pairs, RewardBench or JudgeBench pairs, synthetic pairs made by degrading one answer.

## What exactly do we probe?

- **Which token and layer?** The last prompt token before the verdict (predictive, before the model commits) versus the verdict token itself (reads out the decision). Which one answers "can we *detect* bias coming"?
- **Probe target.** Biased-vs-consistent, or chosen-slot (A/B)? Chosen-slot is trivially decodable and will dominate. A bias probe must predict inconsistency *beyond* what the chosen slot already tells us. Balance classes by chosen slot, or report accuracy within each slot.
- **Which model?** Instruct versus base. Open-weight model size that fits Colab, and a judge prompt format that the model follows reliably.
- **Label tokens.** "A"/"B", "1"/"2", or "first"/"second" may each carry different biases and tokenization effects.

## Confounds to control

- **Length and verbosity bias:** a judge may prefer the longer answer, which can correlate with slot if lengths aren't balanced.
- **Self-preference and style:** the model may favor outputs resembling its own.
- **Prompt template:** vary the template wording and check the direction survives.
- **The probe reading content difficulty:** inconsistent pairs may simply be harder or closer pairs, so the probe could detect "hard pair" rather than "position-driven verdict". Control by matching on gold quality gap or margin.
- **Null controls:** shuffled labels, a random direction of equal norm, and a probe trained on the chosen-slot label alone.

## Evaluation

- Detection: accuracy and AUROC for biased-vs-consistent, with a majority-class baseline. Expect class imbalance, since most strong judges are mostly consistent.
- Generalization: across templates, across datasets (truth pairs → quality pairs), across models if the dimension allows.
- Do MM and LR probes differ the way they did in notebook 01 (LR more accurate, MM more causal)?

## Steering follow-up

- Does subtracting the bias direction reduce the flip rate under order swap?
- Does it hurt accuracy on gold-labeled pairs? Success means more consistency *without* losing correctness, not just a judge that always answers the same way.
- Does adding the direction create bias in a previously consistent judge (causal check)?
- What is the right scale and layer range, and do we reuse notebook 01's "gap along the direction" scaling?

## Practical questions

- Compute budget: two forward passes per pair, plus sampling if we separate bias from uncertainty.
- Sample size needed for a stable probe given a low bias rate.
- Which repos/papers define the standard measures (position consistency, preference fairness) so numbers are comparable? Worth a quick literature pass before building.
