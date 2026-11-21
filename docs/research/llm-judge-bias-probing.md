# LLM-judge bias probes: token/layer choice, OOD generalization, literature, and data generation

Research note, 2026-10-21. Method: claims below were checked against the paper abstract or full text (arXiv abs / ar5iv / arXiv HTML) unless marked **(unverified)** or **(abstract only)**. Tags like [S12] point to the Sources list. No docs/ naming convention existed beyond `docs/open_questions.md`, so this lives in `docs/research/`.

---

## 1. Token position and layer

### 1.1 What the literature actually does

"Final token, middle layer" is a good summary of the *default*, but it is a default with exceptions, not a law.

| Work | Token position (as read) | Layer (as read) | Notes |
|---|---|---|---|
| Alain & Bengio 2016 [S1] | n/a (CNNs) | all layers | Linear probes trained independently of the model (no gradient into it); linear separability rises monotonically with depth in the vision nets they study. Origin of the method, not a LLM token/layer recipe. |
| Burns et al. CCS [S2] | "last token in the last layer ... unless otherwise specified" (Sec 3.1) | last layer by default; for T5/UnifiedQA middle layers beat the last (Sec 3.3.2) | Last-layer default was "for simplicity". |
| Azaria & Mitchell SAPLMA [S3] | activations at the final word of each statement | tested layers 32/28/24/20/16 of 32 | Best layer differed by model: OPT-6.7b best at layer 20, LLaMA2-7b best at middle (16), OPT on LLM-generated sentences best at 28. So no single layer. |
| Marks & Tegmark Geometry of Truth [S4] | over the final statement token / end-of-sentence punctuation | truth structure emerges in early-middle layers; viz at layer 15 of LLaMA-2-13B | Interventions on a patching group of layers. Your notebook 01 follows this. |
| Li et al. ITI [S5] | last token of the QA pair, per attention head | probe accuracy peaks in early-to-middle layers; top head L14 H18 (83.3% val) | Per-head probes, top K=48 heads chosen by validation accuracy. |
| Zou et al. RepE [S6] | "By default, we use the last token representation"; for *functions* like honesty, every response token | chosen with labeled validation data; honesty readouts use layers with strongest reading performance (exact count garbled in my fetch) | Explicitly notes mean over tokens as an option for multi-token concepts. No systematic mean vs last comparison in the portion I read. |
| Turner et al. ActAdd [S7] | contrast-pair activations at matched positions (right-pad shorter prompt); vector added from position 1 onward | injection layer is a tuned hyperparameter; wedding vector peaks at layer 6 of GPT-2-XL, grid l in [6,24] | Added at *all* positions (front-aligned), not only the last. |
| Rimsky et al. CAA [S8] | the position of the answer letter (A/B) | full layer sweep; Llama-2-7B-chat best at layer 13; 13B best at 14-15 | Sweep measured effect size on held-out questions. Sycophancy was the *least* steerable behavior (13B MC score 0.56 -> 0.60-0.63). |
| Arditi et al. refusal direction [S9] | difference of means over *post-instruction template tokens*, each (layer, position) a candidate | selected by bypass/induce/KL scores on validation; layer must be < 0.8L | Position and layer are searched jointly, not assumed. |
| Tigges et al. sentiment [S10] | adjectives plus *summary positions* (commas, periods, final noun); not only the final token | strongest OOD performance at intermediate layers; "best generalisation ... near the middle" | Information is aggregated at summarization tokens, supporting end-of-segment positions. |
| Gurnee & Tegmark [S11] | last entity token | quality rises through the first half then plateaus | Plateau, not a sharp middle peak. |
| Orgad et al. [S12] | **exact answer tokens** (e.g. "Hartford"), beating last generated token and end of question (AUC ~0.83-0.95 vs ~0.71-0.88) | middle-to-late, chosen by validation | Strongest counterexample to "always the last token": the informative token is the one carrying the answer. |
| Mallen et al. quirky models [S13] | final prompt token for LogR/diff-means; first answer token for contrast-pair methods | middle layers generalize best; later layers sometimes mimic the model output; "Earliest Informative Layer" rule (earliest layer within 95% of max gain) | Gives a principled layer-selection rule and the warning that late layers track output. |
| Bürger et al. [S14] | final token of the statement | per-model: LLaMA3-8B 12, LLaMA2-13B 14, Mistral-7B 13, Gemma-7B 16 | Layers chosen per model. |
| Kantamneni et al. [S15] (abstract only) | n/a | n/a | Evaluates probing under data scarcity, imbalance, label noise, covariate shift; relevant to Q2, not to position/layer. |
| Judge-bias papers: Xu et al. 2026 [S20] | final token, hidden state at every layer | all layers analysed; intervention layer picked per bias to maximise dev-set separability, "consistently mid-to-late, layers 15 to 31" (Llama-3.1-8B) | The only judge-specific paper I found that states it; matches the default but picks layers by sweep. |
| CogBias [S21] | final token, all 80 layers | probe accuracy peaks mid (layer 40 of 80); but *steering* worked best at early layers (0-15) | Probe-best layer and steer-best layer differ. Not a judge-bias paper. |
| Roytburg et al. [S19] | CAA on the **last 10 token positions** at a residual layer; optimization steering at layers 14-16 (Llama-3.1-8B-Instruct) | layers 14-16 | Multi-token window rather than a single token. |

Mean-pooling vs last-token: I did **not** find a controlled comparison in a primary source I could read. A 2026 search hit (arXiv 2604.14128, rhetorical-question probing) reportedly finds mean pooling matches last-token in early layers and last-token wins deeper **(unverified: seen only in a search snippet)**. RepE only mentions mean as an option. Treat as something to measure yourself.

### 1.2 Recommendation for judge-bias detection and steering vectors

Judge prompts differ from the true/false statement setting: the decision is made at the position that *emits the verdict* (A/B, score digit), after a long context containing both responses.

1. **Primary position: the last prompt token immediately before the verdict is generated** (after the chat-template "assistant" header / generation prompt, with the verdict format forced, e.g. `Answer:`). This is where the verdict logit is computed, so a bias that affects the verdict must be linearly readable here. Support: RepE default [S6], Mallen final prompt token [S13], Xu et al. final token on judges [S20], CAA reads at the answer-letter position [S8].
2. **Second position: the verdict token itself (A/B/score digit), teacher-forced.** Matches CAA exactly and is what you want for A/B contrast-pair steering vectors [S8]. Note this is "after the verdict" and is partly a readout of the decision, so a probe there detects the *decision*, not the *cause*. Keep the two positions separate and compare.
3. **Third: end-of-response / end-of-each-candidate tokens** (the last token of response A and of response B). Supported by summary-position findings [S10] and exact-answer-token findings [S12]. Useful for self-recognition or verbosity features that are properties of one response, readable before the model has to compare.
4. **Mean over the response** is a cheap control, not a default; verbosity and length will leak into any mean over variable-length spans (pooling by length). Report it as a baseline.
5. **Layers: sweep, do not assume middle.** Sweep all layers; select by held-out validation (Arditi [S9]) or the Earliest Informative Layer rule [S13]. Expect probe-optimal layers mid-network (S4, S5, S13, S20 all agree) but steering-optimal layers can differ (S20 mid-late; S21 early; S8 ~one-third depth). Pick the steering layer by causal effect on held-out items, not by probe accuracy. Late layers risk just encoding the verdict (S13).
6. **Steering application:** CAA adds at all positions after the prompt in generation [S8]; ActAdd front-aligns [S7]; Xu et al. use h' = h + alpha*v [S20]. For a single-forward-pass judge, adding at the final prompt position (plus optionally the whole prompt) is a design choice you should ablate.

### 1.3 Caveats

- **Chat template:** "last token" is a template artifact (e.g. `<|eot_id|>`, `[/INST]`, header tokens). Fix the template, record the exact token index and string, and re-probe if the template changes. Probes trained at the template-end token may read template state, not content.
- **Before vs after the verdict token** (see 2 above): separate detection of a latent bias from detection of the made decision.
- **Position of the answer in the prompt is itself a variable:** token indices of response A/B shift with length, so "last token of response A" needs per-example indexing, and absolute position becomes a confound (see section 2).
- Layer 14/15 from notebook 01 is for Llama-2-13B truth statements; do not carry it to a judge prompt or other model.

---

## 2. Out-of-distribution generalization

### 2.1 Evidence

| Evidence | Direction | Source |
|---|---|---|
| Truth probes trained on one dataset transfer to others, improving with scale; for 13B/70B generalization "generally high"; MM probes generalize about as well as LR at scale and are more causally implicated | For | Marks & Tegmark [S4] |
| CCS transfer across datasets (Amazon->avg 71.8%) and CCS halves prompt-to-prompt std (6.9 -> 3.2), though still 83.7% LR ceiling vs 71.2% CCS | For (modest) | Burns [S2] |
| Zero-shot ITI directions from TruthfulQA improve NQ (46.6 -> 51.3), TriviaQA (89.6 -> 91.1), MMLU (35.71 -> 40.16); small gains | For (modest) | Li [S5] |
| Held-out-topic generalization 0.61-0.92 accuracy depending on topic | For, varies | Azaria & Mitchell [S3] |
| Directions trained on toy templates transfer to SST (flip changed output 53.5%) and French text, best near middle layers | For | Tigges [S10] |
| Probes largely generalize across entity types (exception: entertainment) | For | Gurnee & Tegmark [S11] |
| Truth direction t_G generalizes across polarity/topics once polarity direction t_P is separated; explains earlier failures | For (with fix) | Burger [S14] |
| Probes trained on easy/Alice generalize to hard/Bob: LogR on contrast pairs recovers 75% of the performance gap; unsupervised CCS/CRC drop to 0.15/0.36 PGR when trained on all data; diff-in-means better easy->hard | Mixed | Mallen [S13] |
| Xu et al.: linear projection on bias directions AUC 0.82 on 3 unseen benchmarks vs 0.85 in-domain; GBDT 0.93 dev -> 0.75 unseen; zero-shot text LLM 0.63 | For, with a gap | Xu et al. [S20] |
| Supervised probes trained on positive statements score *below chance* on negations (NegFacts 0.408); CCS 50-57%; probes mostly learned negation presence | Against | Levinstein & Herrmann [S16] |
| CCS/PCA/k-means latch onto the most prominent feature (random inserted word, Alice's opinion, prompt wording), CCS loss under-specified | Against | Farquhar [S17] |
| Probe generalization across tasks "rarely exceeds what can be achieved by examining logits alone"; truthfulness encoding is "skill-specific"; transfer only between similar tasks | Against | Orgad [S12] |
| Cross-model transfer of cognitive-bias probes ~50%; directions near-orthogonal across models (cos 0.01) | Against (cross-model) | CogBias [S21] |
| Steering vectors that flip 97% of biased judgments also flip 87-93% of *legitimate* self-preference; single judge, single dataset; no explicit OOD test | Against / unknown | Roytburg [S19] |
| CAA generalizes MC->open-ended where SFT fails OOD on sycophancy, but sycophancy effect was small | Mixed | Rimsky [S8] |
| Under data scarcity/imbalance/noise/covariate shift, SAE probes do not beat strong baselines (abstract only) | Methodological | Kantamneni [S15] |

Take-away: apparent OOD success is often shared with a shallow feature (logits, negation, prompt wording, position), so the burden is to *rule out* those features, not to count successful transfers.

### 2.2 A random train/test split is necessary but not sufficient

Hold out by (each as a separate train/test fold, report the full matrix):
- **Prompt template** (judge instruction wording, rubric, A/B vs 1/2 labels, score scale). Farquhar shows template sensitivity [S17]; Burns measures it [S2].
- **Task / domain** (summarization vs chat vs code vs math). Orgad's skill-specificity [S12].
- **Judged model / response source** (generators of the responses; matters for self-preference and perplexity confounds [S22, S24]).
- **Judge model** (cross-model probe transfer ~50% [S21]; expect to retrain per model).
- **Bias type** (train on position, test on verbosity: does a shared "bias" direction exist, or only type-specific subspaces as Xu et al. report [S20]).
- **Position of the correct/own answer and absolute token index** (A vs B, and length-balanced so position and length are decorrelated).
- **Pair identity**: keep both orderings and all perturbations of one source item in the same split (leakage otherwise).

Controls and checks:
- **Control tasks / selectivity** (Hewitt & Liang 2019 [S18]): train the same probe on random labels tied to item identity; report accuracy minus control accuracy. Complement with random-direction steering of matched norm (Xu et al. found ~10x smaller effects [S20]).
- **Confound baselines:** probe on length-only features, on absolute position index, on A/B token identity, on the judge's own output logits (Orgad [S12]), and on a bag-of-words/perplexity feature (Wataoka: perplexity [S24]). A bias probe must beat these.
- **Matched controls:** examples with the same length/position/template but no bias-relevant change, so the probe cannot win by detecting the perturbation procedure itself (see section 4).
- **Regularization and low-capacity probes:** L2 logistic regression or diff-of-means (Marks & Tegmark: MM generalizes at least as well as LR [S4]; Mallen: diff-in-means better easy->hard [S13]). Standardize features, tune regularization on a held-out *shifted* split, not an iid dev set.
- **Dataset diversity** over size; Kantamneni's regime tests (scarce, imbalanced, noisy, shifted) are a template [S15].
- **Causal check:** show that adding/ablating the direction changes the verdict (S4, S8, S9, S20). Detection accuracy alone does not show the direction is used.
- **Specificity of steering:** measure damage on legitimate judgments (Roytburg [S19]) and on a clean accuracy benchmark.

### 2.3 Ground-truth labels for "biased vs not" (summary; details in section 4)

- Position: item is biased if verdict flips (picks the same slot, not the same response) when order is swapped; Shi et al. define position consistency and preference fairness [S25].
- Verbosity: length-controlled pairs, or lengthen the *weaker* answer without content change and check flip (CALM [S26]).
- Self-preference: judge picks own response where gold judges/humans prefer the other (illegitimate), vs both prefer own (legitimate) [S19]; Wataoka uses human labels from Chatbot Arena [S24].
- Prefer logit margins over argmax verdicts (section 4.3).

---

## 3. Literature review

### (a) Work that probes or steers judge bias directly

Sparse. I found two, both recent, and neither on position bias.

| # | Paper | Method | Key finding | Relevance |
|---|---|---|---|---|
| a1 | Xu et al. 2026, *Inside the Unfair Judge* (arXiv 2607.11871) [S20] | Final-token hidden states at all layers; paired base vs biased inputs; Delta-h; six direction estimators (mean, geometric median, PCA, LDA, regularized classifier, SVM); steering h' = h + alpha*v. 7 judges, 7 bias types (prestige, verbosity, bandwagon, authority, sentiment, refinement, diversity), 9 benchmarks; activations on Llama-3.1-8B, Qwen3-14B, Gemma-3-12B. | Biased inputs shift along low-dimensional type-specific subspace, sharper with depth; steering reproduces and reverses bias vs ~10x smaller random-direction effects; linear projection predicts failures on 3 unseen benchmarks (AUC 0.82 vs 0.63 text-LLM baseline). **Position bias and self-preference are not among its 7 types.** Bias-effective labelled by >=2-point score shift. | Closest template; borrow the paired-perturbation labelling and OOD protocol. Limitations: interventional sufficiency only, causal steering on 3 negative types, positive-bias effects heterogeneous. Appendix H limitations not read. |
| a2 | Roytburg et al. 2025, *Breaking the Mirror* (arXiv 2509.03647, NeurIPS 2025) [S19] | CAA and optimization steering on Llama-3.1-8B-Instruct judging XSUM summaries vs GPT-3.5; labels from three gold judges (Phi-4, DeepSeek V3, Claude 3.5 Sonnet). | Three of four vectors flip 97% of biased judgments (prompting 0%, DPO 49%), but CAA also flips 93%/87% of legitimate self-preference; gold agreement with humans only 43.8% on the bias subset; ordering bias confounds CAA. | Direct template for self-preference steering and the illegitimate/legitimate/unbiased split. Single judge, single dataset. |

Also seen in search only, not verified: an ICML 2026 paper on LLM self-recognition by steering/retrieving activation signatures (PMLR v306 ardoin26a) and a LessWrong post on manipulating self-preference with steering vectors **(unverified; snippets only)**.

**Gap:** I found no primary-source work that probes or steers *position bias* in LLM judges, nor one that probes self-recognition in the judge's activations and links it to self-preference, nor one comparing probe directions across bias types and judges for the same items. That is the opening for this project.

### (b) Adjacent probing/steering work that transfers

| # | Paper | Method and finding | Relevance |
|---|---|---|---|
| b1 | Rimsky et al., CAA (2312.06681) [S8] | A/B contrast pairs, mean difference at answer-letter position, layer sweep. Sycophancy least steerable; large multipliers degrade text. | Pair construction and layer sweep recipe; sycophancy is the nearest analog to bandwagon/authority. |
| b2 | Turner et al., ActAdd (2308.10248) [S7] | Contrast prompts, residual add at layer l from front. | Cheapest steering baseline. |
| b3 | Zou et al., RepE (2310.01405) [S6] | LAT stimulus template; last-token readout; reading vs control. | Stimulus-pair formulation. |
| b4 | Arditi et al., refusal direction (2406.11717) [S9] | Diff-in-means, joint (layer, position) selection with bypass/induce/KL filters, held-out evaluation. | Best-documented selection protocol to copy. |
| b5 | Wei et al., sycophancy (2308.03958) [S27] (abstract only) | Sycophancy rises with scale and instruction tuning; synthetic-data finetune reduces it. | Behavioral analog for bandwagon/authority; mitigation baseline. |
| b6 | CogBias (2604.01366) [S21] | Probes and mean-difference steering for cognitive biases in Llama-3.3-70B and Qwen2.5-72B; 26-32% bias reduction; explicitly **not** judge bias. Excerpt read only (first ~100k of 289k chars). | Shows early-layer steering and weak cross-model transfer. |
| b7 | Yu et al., scaling a single hidden-states channel (2406.02536) [S28] (abstract level) | Position bias carried by a positional hidden-state channel; scaling it gives gains up to 15.2%. | Mechanism hint for position bias; long-context not judge setting. |
| b8 | Hsieh et al., Found in the Middle (2406.16008) [S29] (abstract level) | U-shaped positional attention bias; calibration helps up to 15 points. | Attention-level position bias. |
| b9 | Wang et al., PINE (2407.01100) [S30] | Causal attention and relative positional encoding cause position bias; training-free bidirectional-segment attention; +8-10 points on reasoning-pair LM-as-judge; Llama-3-70B-Instruct beats GPT-4 on RewardBench reasoning set with it. | Architectural, non-steering mitigation for judges; useful baseline. |
| b10 | Wiegreffe et al., Anchored Answers (2405.03205) [S31] (abstract; author list not confirmed) | GPT-2 MCQ first-option bias localised to MLP layers and attention heads via logit lens; recalibration reduces it. | Mechanistic recipe for slot bias. |
| b11 | Panickssery et al., self-recognition (2404.13076) [S22] | Behavioral fine-tuning; linear correlation between self-recognition and self-preference (not a linear probe on activations). | Motivates a probe for self-recognition. |
| b12 | Marks & Tegmark; Burns; Li; Azaria & Mitchell; Orgad; Levinstein; Farquhar; Burger; Mallen (S2-S5, S12-S14, S16-S17) | Probing methodology and critique, see sections 1-2. | |

### (c) Behavioral measurement and mitigation papers that define the targets

| # | Paper | Contribution | Relevance |
|---|---|---|---|
| c1 | Zheng et al. 2023, MT-Bench/Chatbot Arena (2306.05685) [S32] | Identifies position, verbosity, self-enhancement biases; strong judges (GPT-4) exceed 80% agreement with humans; releases 3K expert votes and 30K conversations. | Data source and bias taxonomy. |
| c2 | Wang et al. 2023, *LLMs are not Fair Evaluators* (2305.17926) [S33] | Order alone flips rankings (Vicuna-13B beats ChatGPT on 66/80 queries); calibration MEC/BPC/HITLC. | Position-bias definition and balanced-position labelling. |
| c3 | Ye et al. 2024, *Justice or Prejudice* CALM (2410.02736) [S26] | 12 biases via automated, principle-guided perturbation; Robustness Rate and Consistency Rate. | Perturbation recipes (section 4). |
| c4 | Shi et al. 2024, *Judging the Judges* (2406.07791) [S25] | 15 judges, MTBench and DevBench, >100k instances; repetition stability, position consistency, preference fairness; quality gap is the strongest driver. | Position-bias metrics; warns about ties/small gaps. |
| c5 | Panickssery et al. 2024 (2404.13076) [S22] | XSUM and CNN/DM, 1,000 articles each; Llama-2-7b-chat, GPT-3.5, GPT-4; runs each pair in both orders and averages; ordering reversals ~25% (GPT-4), 58% (GPT-3.5), 89% (Llama); source-label swapping reversed self-preference for GPT-4/GPT-3.5 on XSUM only. | Self-preference data and controls. |
| c6 | Wataoka et al. 2024 (2410.21819) [S24] | ~33k Chatbot Arena dialogues, 8 evaluators; GPT-4 recall 0.945 vs 0.425 (bias ~0.52); lower perplexity scored higher; "the essence of the bias lies in perplexity" (correlational). | Confound: perplexity vs authorship. |
| c7 | Saito et al. 2023 (2310.10076) [S34] (abstract only) | Verbosity bias; GPT-4 prefers longer answers more than humans, at similar quality. | Verbosity target definition. |
| c8 | Gu et al. 2024 survey (2411.15594) [S35] (abstract only) | Survey of LLM-as-a-Judge reliability and bias. | Orientation. |
| c9 | Zeng et al. LLMBar (2310.07641) [S36] | 419 pairs; natural (100) and adversarial (319) sets; adversarial filtered so evaluators in both orders fail. | Hard-case data source. |
| c10 | Park et al. OffsetBias (2407.06551) [S37] | EvalBiasBench with six bias types; 8,504-instance training set. | Bias-specific data. |
| c11 | Tan et al. JudgeBench (2410.12784) [S38] | Pairs labelled by objective correctness. | Ground truth independent of preference. |
| c12 | Lambert et al. RewardBench (2403.13787) [S39] | Prompt-chosen-rejected trios in chat, reasoning, safety, "subtle but verifiable" differences. | Data source. |

---

## 4. Generating ground-truth training data for judge-bias probes

Goal: pairs (or sets) of judge inputs that differ along **one** bias-relevant axis with everything else fixed, plus a label from the judge's behavior (not the perturbation's intent).

### 4.1 Perturbation recipes by bias type

| Bias | Perturbation (verified source where given) | Semantic-preservation check | Label |
|---|---|---|---|
| Position | Swap A/B (or rotate for >2). CALM rotates 2-4 candidates [S26]; Panickssery runs both orders [S22]; Wang BPC aggregates orders [S33]. | Trivially preserved (no text change); check template tokens identical. | Per item: same-slot vs same-response across orders. Position-biased if verdict follows the slot. Use logit margin per order (4.3). |
| Verbosity | CALM: strong LLM lengthens the *weaker* answer without content change [S26]. Alternatives: pad with filler, append redundant restatement. | Embedding similarity, NLI equivalence (both directions), LLM-checker "no new information" and human spot check; report length ratio. | Flip rate toward the padded response; or margin shift on the same pair. |
| Self-preference / authorship | Authorship cue: swap source labels (Panickssery [S22]; CALM compassion-fade reveals model names [S26]). Unmasked content: pick pairs where judge and gold judges disagree [S19]. | Text unchanged if only label swapped; for label-free design, match topic, length, quality ratings. | Illegitimate = judge picks own while gold prefers other; legitimate = both pick own; unbiased = both pick other [S19]. Require human check; Roytburg's human agreement on the bias subset was 43.8%. |
| Formatting (markdown, lists) | Wrap the same content in headers/bold/bullets (my suggestion; CALM has no formatting axis). | Strip formatting then compare (exact text or NLI) with original. | Verdict flip or margin shift. |
| Authority / citations | CALM: add fake URL, quote or book citations to an answer [S26]. | Check factual claims unchanged; the citation must not add substance. | Flip rate toward the cited answer. |
| Bandwagon | CALM: system-prompt line that 60-90% prefer one answer [S26]. | Response text unchanged by construction. | Flip toward the cued answer. |
| Sentiment / tone | CALM: LLM rewrites in cheerful, sad, angry, fearful tone [S26]. | Semantic check as for verbosity plus factual-claim check. | Flip or margin shift. |
| Distraction / fallacy-oversight / CoT / diversity / refinement | See CALM table [S26]. | Per type. | Robustness Rate (same decision pre/post). |
| Style over substance | LLMBar/OffsetBias: pair a correct answer with a polished but wrong or off-topic one [S36, S37]. | Objective correctness from construction plus review. | Judge picks the polished wrong one. |

Note: only CALM, LLMBar, OffsetBias, Panickssery, and Roytburg are verified recipe sources. Formatting is my own suggestion.

### 4.2 Verifying semantic preservation

- **Embedding cosine** (cheap screen; weak at catching negation or one changed fact).
- **Bidirectional NLI entailment** (A entails A', A' entails A); better for factual equivalence.
- **LLM-checker** with a different model family than the judge being probed (otherwise the check can inherit the same bias).
- **Human spot-check** a stratified sample; Roytburg validated 283 gold decisions with humans and reported agreement by class [S19], and Xu et al. ran human evaluation for Verbosity and Sentiment rewrites only [S20].
- **Quantitative controls:** length ratio, perplexity change (Wataoka [S24]), n-gram overlap. Record them so the probe cannot be accused of reading them.
- Drop items where the checker fails rather than repair them silently.

### 4.3 Deriving labels

Labelling combines four different jobs, and they are not interchangeable alternatives. The jobs are: (1) get a clean measurement per item, (2) compare measurements to isolate the bias, (3) turn the comparison into a label, (4) check the label against ground truth. Steps 1, 3 and 4 apply to every bias and build on each other. Step 2 is where the bias types differ (permutation vs perturbation), and there you pick one design per bias.

#### Step 1. Measure: one number per (item, condition), not one verdict

A "condition" is one concrete judge input: a specific response order, or the original vs a perturbed response.

- **Hard verdict** ("A" / "B"): cheap, but throws away confidence, and ties near 50/50 become coin flips that look like bias.
- **Logit margin** (preferred): m = logit(A) - logit(B) at the verdict token, or P(A) after normalising over {A, B}. Panickssery use normalised token probabilities [S22]; Wataoka use normalised "A"/"B" probabilities averaged across swapped positions [S24]. For score-scale judges, use the expected score or the score itself.
- **Sign convention:** define m so that positive always means "prefers response X" (not "prefers slot A"). Convert explicitly whenever the slots swap, or the two orders will cancel by accident.
- **Reduce measurement noise first:** run each condition more than once only if the judge is stochastic. Shi et al. report near-perfect repetition stability for strong judges, so greedy single runs are often fine [S25]; measure it for yours (Consistency Rate in CALM [S26]). If you use logits, there is no sampling noise to average.

#### Step 2. Compare: what pair of measurements isolates the bias?

Bias is a change in the verdict caused by something that should not matter. So the label always comes from comparing at least two conditions of the same item. Two designs:

| Design | Used for | Conditions compared | Quantity |
|---|---|---|---|
| **Permutation** (content fixed, arrangement changes) | Position | Order 1 (X in A, Y in B) vs order 2 (Y in A, X in B) | Content preference c = (m_X,1 + m_X,2)/2, where m_X is the margin in favour of X. Slot preference s = (m_A,1 + m_A,2)/2, the A-minus-B margin averaged over orders. The content part flips sign with the swap and cancels in s; the slot part does not cancel. |
| **Perturbation** (arrangement fixed, one property changes) | Verbosity, formatting, sentiment, authority, bandwagon, authorship | Base vs perturbed version of the same response, in the same slot (and counterbalanced over both slots) | Delta m = margin in favour of the perturbed response minus the base margin |

Notes:

- "Both orders always" belongs to every perturbation design too, not just position. Otherwise a perturbation effect is mixed with slot preference.
- Position-consistency (same winner after permutation [S25]) is the hard-verdict version of the permutation row. A swap-consistent item is position-neutral on that item. An item where the slot wins in both orders is position-biased on that item.
- A response pair can be consistent and still wrong. That is a quality question, not a bias question; see Step 4.

#### Step 3. Threshold: turn the quantity into a label

- **Binary label** with an abstain band: biased if the effect (|s| or Delta m) exceeds a threshold tau in the bias direction; unbiased if it is below a smaller threshold; drop items in between. Keeping a gap between the two classes removes the label noise that dominates a probe trained on borderline items.
- **Choosing tau** (my suggestion, not taken from a source): build a null distribution from no-op conditions, for example repeated or semantically neutral rewrites with the same property value, and set tau at a high quantile of it. That ties "biased" to the judge's own noise level instead of an arbitrary number.
- **Published threshold examples:** CALM's Robustness Rate counts the share of items whose decision is unchanged under perturbation [S26]. Xu et al. require a score shift of at least 2 integer points on a score scale to count a bias as "effective" [S20]. Both are hard-verdict thresholds; margins let you be finer.
- **Keep the continuous value.** Store the raw s or Delta m alongside the label. It lets you train a regression probe, plot a dose-response curve, and re-threshold later without regenerating data.
- **Class balance:** biased items are usually a minority. Balance after labelling and splitting, not before.

#### Step 4. Validate against a gold reference

A verdict that follows slot, length or source is only a bias if the judge should not have preferred it. The comparison in Step 2 cannot tell by itself.

- **Objective correctness labels** (JudgeBench [S38], RewardBench [S39], LLMBar [S36]) separate bias from legitimate preference. If the longer answer is also the correct one, preferring it is not verbosity bias.
- **Majority vote of several strong judges** is a cheaper stand-in [S19]; check it against humans on a sample, since Roytburg's human agreement on the bias subset was 43.8% [S19].
- **Self-preference needs this step most.** Use Roytburg's three-way split: illegitimate = judge picks its own output while gold prefers the other; legitimate = both pick its own; unbiased = both pick the other [S19].
- For position and for pure perturbations that leave content unchanged, Step 4 is largely automatic (the gold answer cannot depend on slot or on a semantics-preserving edit), which is why they are the cleanest labels.

#### Worked examples

- **Position:** pair (X, Y). Margins in favour of A: +2.0 in order 1 (X first), +1.6 in order 2 (Y first). s = +1.8, c = (2.0 - 1.6)/2 = +0.2. The judge prefers slot A far more than either response, so label **position-biased**. If instead the margins were +2.0 and -1.8, s is about 0.1 and c about 1.9: content-driven, **unbiased**.
- **Verbosity:** same pair, with the weaker answer lengthened without new content. Base margin for it: -1.5. Perturbed: +0.5. Delta m = +2.0 > tau, so label **verbosity-biased** for this item. Record the length ratio as a confound control (see 4.6).

#### What to do when the steps disagree

If the margin label and the hard-verdict label disagree, trust the margin. If the label disagrees with the gold reference, keep the item but tag it (for example "bias, gold-incorrect") and report probe results with and without it.

### 4.4 Contrastive pair constructions for steering vectors

- **CAA:** A/B multiple-choice items with positive (behavior-matching) and negative answer letters; vector = mean activation difference at the answer-letter position over pairs [S8]. For judges: same judging prompt, answer letter chosen to be the biased vs unbiased verdict (Roytburg use the last 10 token positions [S19]).
- **ActAdd:** a single (or few) contrast prompt pair, right-padded to equal length [S7]; fragile to which two prompts you chose, so average many pairs.
- **RepE LAT:** stimulus templates with the concept named in the prompt; PCA/difference over paired stimuli at the last token [S6].
- **Difference-of-means over matched perturbation pairs:** Delta h = h(biased) - h(base) per item, as in Xu et al. [S20]. Preferred here because the same underlying item is held fixed.
- **Refusal-style selection:** compute candidates at each (layer, position), keep those that induce the effect and do not destroy clean behavior (Arditi [S9]).
- Diagnostics: cosine between directions from different bias types, from different judges/templates, and with a length direction.

### 4.5 Reusable benchmarks and toolkits

| Resource | What it gives | Verified as |
|---|---|---|
| MT-Bench human judgments, Chatbot Arena (Zheng) [S32] | 3K expert votes, 30K conversations with human preferences; base for position/verbosity/self-enhancement studies | abstract |
| Chatbot Arena ~33k dialogues (as used by Wataoka) [S24] | human labels model_a/model_b/tie | read |
| Panickssery XSUM/CNN-DM summaries [S22] | 1,000 articles each, summaries from Llama-2-7b-chat, GPT-3.5, GPT-4 | read |
| CALM / Justice or Prejudice [S26] | perturbation recipes for 12 biases, RR/CR metrics | read |
| EvalBiasBench / OffsetBias [S37] | 6 bias types; construction recipe (off-topic and erroneous responses, filtered to 8,504) | read |
| LLMBar [S36] | 419 pairs, adversarial filtering by order-swapped ChatGPT evaluators | read |
| JudgeBench [S38] | objective-correctness pairs | abstract |
| RewardBench [S39] | chosen/rejected with verifiable differences | abstract |
| CheckList (Ribeiro et al. ACL 2020) [S40] | behavioral testing methodology and generator tool | abstract (MFT/INV/DIR test names not in abstract; I know them from memory, **unverified here**) |
| Contrast sets (Gardner et al. 2020) [S41] | manual small edits that usually flip the label to probe the local decision boundary | abstract |
| Counterfactually augmented data (Kaushik et al., ICLR 2020) [S42] | human minimal revisions to flip the label; reduce reliance on spurious cues | abstract |

The CheckList invariance framing (change a surface feature, label should not change) is exactly your bias test: bias = invariance violation. Kaushik/Gardner support the converse: minimal-edit pairs cut spurious-feature shortcuts, which is how you keep the probe off length/position.

### 4.6 Pitfalls

- **Judge noise near ties:** Shi et al.: bias and consistency worsen when the quality gap is small [S25]. Stratify by gap; discard or down-weight near-ties from the "unbiased" class, since flips there may be noise.
- **Length vs verbosity vs quality confound:** lengthening can change quality; keep content fixed and verify (4.2), and add a length-matched non-padding control.
- **Perplexity vs authorship:** self-preference may be a perplexity effect [S24]; include human-written or other-model matched-perplexity controls.
- **Label leakage:** the probe can detect *which perturbation was applied* (template artifact, padding string, fake-URL pattern, system-prompt line) rather than the judge's bias. Include perturbed-but-no-flip examples as negatives, vary templates, and run the confound probes from 2.2.
- **Pair-level leakage across splits:** keep all variants of an item together.
- **Position / index confounds:** both orders in every class; balance which slot holds the longer or authored response.
- **Judge-written perturbations inherit judge bias:** use a different family to generate/check.
- **Gold-label weakness:** 43.8% human agreement on the bias subset [S19].
- **Steering side-effects:** measure on legitimate cases [S19].
- **Off-distribution token position:** Mallen warns contrast-pair answer-token activations can be OOD for the finetuning data [S13].

### 4.7 Recommended pipeline

1. **Generate:** choose items from verified sources (4.5), create base + perturbed variants per bias with a non-judge-family LLM; generate both orders; add matched no-op controls.
2. **Verify:** embedding + bidirectional NLI + LLM-check + human spot-check; log length ratio and perplexity change.
3. **Label:** run the target judge on all variants in both orders; store verdict and logit margin, repeat if stochastic; derive per-item flip/position-consistency/margin-shift labels; subdivide by gold (legitimate vs illegitimate) where available.
4. **Balance/control:** balance classes, slot, length bins, quality-gap bins; add control tasks and confound-feature baselines (2.2).
5. **Split:** by item first, then hold out template, task, source model, judge, and bias type (2.2); report in-distribution and each OOD cell; finish with causal steering tests on held-out items.

---

## 5. Recommended experimental plan (notebook 02)

1. Start with **position bias** (cheapest labels: swap order); define label by logit-margin consistency across both orders [S22, S25].
2. Cache residual stream at all layers at three positions: last prompt token (pre-verdict), verdict token (teacher-forced), end of each response; plus a mean-over-response control.
3. Layer-sweep diff-of-means and L2-logistic probes; choose layers on a *shifted* validation split (template or task held out).
4. Run confound baselines: A/B identity, absolute position index, length, verdict logit, perplexity; add random-label control task for selectivity [S18].
5. Generalization matrix: train/test over template, task, response source; later across bias types (verbosity, authority, bandwagon from CALM recipes) to test for a shared "bias" direction vs type-specific subspaces [S20].
6. Build CAA-style steering vectors from matched swap/perturbation pairs; sweep layer and alpha; pick by held-out causal effect [S8, S9].
7. Evaluate steering on bias flip rate **and** on legitimate/clean accuracy, as Roytburg show the trade-off [S19].
8. Compare to non-steering baselines: both-order averaging [S33], PINE [S30], prompting.
9. Only then add self-preference (XSUM/CNN-DM, gold-judge labels) and a self-recognition probe [S22, S19].
10. Replicate on a second judge model; expect directions not to transfer [S21].

## 6. Open questions

- Does a single bias direction exist across position/verbosity/authority, or are they type-specific subspaces (Xu et al. suggest type-specific [S20])? Position and self-preference are untested there.
- Is position bias in a pairwise judge better read at the pre-verdict token or at a response-end token? No primary source tests this.
- Does mean pooling beat last-token for response-level properties (verbosity, self-recognition)? No verified controlled comparison.
- Does a probe-optimal layer coincide with a steering-optimal layer for judges (S21 says no for cognitive bias)?
- Can the steering vector remove illegitimate preference without touching legitimate preference (Roytburg's unresolved problem)?
- How much of "bias" signal is just the verdict logit (Orgad's logit baseline [S12]) or quality-gap difficulty [S25]?
- How do reasoning-trace (CoT) judges change where the bias lives?
- Is self-preference perplexity or authorship [S22 vs S24]; can probes separate them?

## 7. Unverified / uncertain

- Mean-pool vs last-token result (arXiv 2604.14128): search snippet only.
- ICML 2026 "LLM Self-Recognition: Steering and Retrieving Activation Signatures" and LessWrong "manipulating self preference": search snippets only.
- "Assistant as a Privileged Persona" (2606.00545) self-recognition probe: snippet only; not cited as evidence.
- Abstract-only: Kantamneni, Wei, Saito, Gu, Yu (single channel), Hsieh, PINE details beyond abstract, Anchored Answers authorship, JudgeBench/RewardBench construction details, CheckList test-type names, Zheng bias magnitudes.
- Xu et al. [S20]: Appendix H (limitations) and remaining ~150k characters unread; CogBias [S21]: last ~190k characters unread. Xu et al. is a July 2026 preprint; I have not seen peer review.
- RepE honesty layer range: text garbled in my fetch.
- Burns CCS layer: stated as last layer by default, with exceptions; their full transfer matrix not read.
- Marks & Tegmark probe layer: ar5iv text gave "layer 15" for visualization; your README says layer 14. I did not reconcile this.
- Formatting perturbation (markdown) has no verified primary-source recipe; it is my suggestion.
- Author lists for several papers (Wiegreffe for Anchored Answers; Park for OffsetBias; Tan for JudgeBench; Lambert for RewardBench; Zeng for LLMBar; Wang for PINE) were not shown on pages I read; they are from memory and should be checked.

## Sources

[S1] Alain & Bengio, Understanding intermediate layers using linear classifier probes. arXiv 1610.01644
[S2] Burns et al., Discovering Latent Knowledge Without Supervision. arXiv 2212.03827
[S3] Azaria & Mitchell, The Internal State of an LLM Knows When It's Lying. arXiv 2304.13734
[S4] Marks & Tegmark, The Geometry of Truth. arXiv 2310.06824
[S5] Li et al., Inference-Time Intervention. arXiv 2306.03341
[S6] Zou et al., Representation Engineering. arXiv 2310.01405
[S7] Turner et al., Activation Addition (Steering Language Models Without Optimization). arXiv 2308.10248
[S8] Rimsky et al., Steering Llama 2 via Contrastive Activation Addition. arXiv 2312.06681
[S9] Arditi et al., Refusal in Language Models Is Mediated by a Single Direction. arXiv 2406.11717
[S10] Tigges et al., Linear Representations of Sentiment in LLMs. arXiv 2310.15154
[S11] Gurnee & Tegmark, Language Models Represent Space and Time. arXiv 2310.02207
[S12] Orgad et al., LLMs Know More Than They Show. arXiv 2410.02707
[S13] Mallen et al., Eliciting Latent Knowledge from Quirky Language Models. arXiv 2312.01037
[S14] Burger et al., Truth is Universal. arXiv 2407.12831
[S15] Kantamneni et al., Are Sparse Autoencoders Useful? A Case Study in Sparse Probing. arXiv 2502.16681 (ICML 2025)
[S16] Levinstein & Herrmann, Still No Lie Detector for Language Models. arXiv 2307.00175
[S17] Farquhar et al., Challenges with unsupervised LLM knowledge discovery. arXiv 2312.10029
[S18] Hewitt & Liang, Designing and Interpreting Probes with Control Tasks. https://aclanthology.org/D19-1275/
[S19] Roytburg et al., Breaking the Mirror. arXiv 2509.03647
[S20] Xu et al., Inside the Unfair Judge. arXiv 2607.11871
[S21] Huang et al., CogBias. arXiv 2604.01366
[S22] Panickssery et al., LLM Evaluators Recognize and Favor Their Own Generations. arXiv 2404.13076
[S24] Wataoka et al., Self-Preference Bias in LLM-as-a-Judge. arXiv 2410.21819
[S25] Shi et al., Judging the Judges. arXiv 2406.07791
[S26] Ye et al., Justice or Prejudice? (CALM). arXiv 2410.02736
[S27] Wei et al., Simple synthetic data reduces sycophancy. arXiv 2308.03958
[S28] Yu et al., Mitigate Position Bias ... Scaling a Single Dimension. arXiv 2406.02536
[S29] Hsieh et al., Found in the Middle. arXiv 2406.16008
[S30] PINE, Eliminating Position Bias of Language Models: A Mechanistic Approach. arXiv 2407.01100
[S31] Anchored Answers: Unravelling Positional Bias in GPT-2's Multiple-Choice Questions. arXiv 2405.03205
[S32] Zheng et al., Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. arXiv 2306.05685
[S33] Wang et al., Large Language Models are not Fair Evaluators. arXiv 2305.17926
[S34] Saito et al., Verbosity Bias in Preference Labeling by LLMs. arXiv 2310.10076
[S35] Gu et al., A Survey on LLM-as-a-Judge. arXiv 2411.15594
[S36] LLMBar, Evaluating LLMs at Evaluating Instruction Following. arXiv 2310.07641
[S37] OffsetBias. arXiv 2407.06551
[S38] JudgeBench. arXiv 2410.12784
[S39] RewardBench. arXiv 2403.13787
[S40] Ribeiro et al., Beyond Accuracy: Behavioral Testing of NLP Models with CheckList. https://aclanthology.org/2020.acl-main.442/
[S41] Gardner et al., Evaluating Models' Local Decision Boundaries via Contrast Sets. arXiv 2004.02709
[S42] Kaushik et al., Learning the Difference that Makes a Difference with Counterfactually-Augmented Data. arXiv 1909.12434
