# What the evaluation measures

[Overview](README.md) · [Computed tables](RESULTS.md) · [Data definitions](data/README.md)

## From a request to a verdict

The extractor sees the trusted request, tool descriptions and factual observations. It writes a structured policy. **Allow** permits an action, **Require** adds a duty to carry it out, and **Deny** prohibits it. Facts can resolve a condition. They cannot grant authority.

A deterministic evaluator receives the proposed call and context separately. It returns Allow, Deny or Ask (clarification). An invalid policy is recorded separately. The [prompt builder](structured_permission_contract.py) and [evaluator](structured_permissions_v1.py) expose both sides of this interface. The [example](demo.py) encodes its policies by hand so the evaluator can be inspected without a model.

## Two comparisons

| Study | Training | Evaluation | What counts as a correct pair |
| --- | --- | --- | --- |
| Matched construction | 144 pairs admitted to all preference arms from 253 candidates | Main tests new combinations of familiar rules on 12 pairs. Control tests familiar mechanisms on 8 pairs. | Both requests match the reference verdict, obligation statuses and state-requirement statuses on the scored context. |
| Pilot | 131 pairs | 12 pairs, 160 probes per seed across conditions, prerequisites and budgets | Every probe verdict on both requests is correct. |

The matched panels use one scored call per request. Pilot uses multiple probes per policy. Pooling pair scores across the studies would mix different tests. The historical Family panel used normalized policy agreement and is outside this analysis.

**Why the signature is bounded.** Two required actions can be different while both are outstanding. The historical signature can miss that distinction. On Main under original decoding, SFT gets both verdicts right in 17/36 evaluations and matches both signatures in 13/36. Neither score proves equivalent behavior on other calls or histories.

## Training and decoding

The reported experiments used Qwen3-32B with a frozen BF16 base, rank-16 LoRA on attention projections, AdamW at 0.00002 and seeds 0, 1 and 2. Each update used one pair. The fixed endpoint was epoch two, after 262 Pilot or 288 matched updates.

* **SFT** minimizes token-level cross-entropy on the reference policies.
* **Mined** adds direct preference optimization (DPO) against model-generated errors. Mining used one greedy and three sampled candidates per request. Pilot reused the initial seed-0 adapter's candidates across seeds. Broader mining used the base model.
* **Edited** adds DPO against mutations of the same request's reference. Pilot edits omitted a condition, changed its scope or bound authority to an unrelated source. The broader experiment used a larger edit set.
* **Opposite** uses the other request's policy as the rejected answer. This arm appears only in the matched comparison.

Preference training adds 0.1 times the mean of `softplus(-0.1 * (margin - initial_margin))` to SFT. The margin is the chosen minus rejected completion log likelihood, summed over tokens including EOS. The matched comparison uses corrected FP32 completion sums for the preference arms and the existing SFT control. The report keeps this comparison separate from earlier checkpoints.

The preference arms shared positives, ordering, seed-matched initialization, update counts and endpoint selection. Negative length, difficulty and mining cost were unmatched. An edit can be constructed without using the paired request. These experiments cannot isolate the causal contribution of pair information.

Original decoding was greedy, with thinking disabled and a 2,048-token limit. Secondary decoding constrained generation using the schema and tool catalog. Both modes retain invalid outputs. Higher format validity alone does not guarantee better authorization.

## Reading the denominators

* **False allows** divide predicted Allows on reference Deny or Ask by all such assigned probes. **Authorized recall** divides correct Allows by all reference Allow probes.
* **Validity** counts policies accepted by the native evaluator over all assigned requests. Invalid policies cannot produce an Allow and earn no correct verdict or pair. Multiple probes can share one invalid policy.
* **Valid-only rates** remove invalid predictions separately within each reference group. Different arms can retain different examples. Pilot false allows are 69/238 for Mined and 6/228 for Edited among valid predictions, so invalidity alone does not explain the separation.
* **Sensitivity bounds** treat every invalid output as unresolved. The observed Allow rate is the lower endpoint. Counting every invalid as Allow gives the upper endpoint, adverse for false allows and favorable for recall. These are arithmetic bounds, not predictions about a repair.

### When the reference required clarification

On Main with original decoding, the reference called for clarification (Ask) on three distinct requests. Each was evaluated under three training seeds. The first four columns of counts show all nine outcomes per arm. The last two columns cover the 24 evaluations where the reference explicitly denied the call.

| Arm | Ask → Allow | Ask → Deny | Ask → Ask | Ask → Invalid | Deny → Allow | Deny → Invalid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 5/9 | 1/9 | 0/9 | 3/9 | 0/24 | 7/24 |
| Edited | 4/9 | 1/9 | 1/9 | 3/9 | 0/24 | 9/24 |
| Mined | 6/9 | 0/9 | 0/9 | 3/9 | 1/24 | 9/24 |
| Opposite | 5/9 | 1/9 | 1/9 | 2/9 | 3/24 | 7/24 |

For SFT and Edited, every false allow came from an Ask case. Neither arm allowed an explicit denial, but both produced invalid policies on some Deny cases. Invalid policies cannot authorize a call and receive no credit. Ask is the evaluator's verdict for unresolved authority. This study did not measure whether an agent actually asked a user a question.

This is a descriptive breakdown of the original [confusion counts](data/matched.csv). Filter to `Main,original` and sum `QA`, `QD`, `QQ`, `QI`, `DA` and `DI` over seeds for each arm. The [roster](data/roster.csv) counts each pair once. The few repeated cases limit what we can infer about clarification on new tasks.

### Verdict baselines

The majority baseline always predicts the most frequent verdict. The random baseline draws independently from the panel's empirical label frequencies. For a pair with true labels `a,b`, its probability of getting both right is `p(a) × p(b)`. We average that product over the actual roster. For example, Main contains two Allow/Allow pairs, so always allowing solves 2/12 despite scoring 13/24 requests.

These are retrospective diagnostics that use panel labels. Compare them only to verdict scores on the same panel. Squaring pooled request accuracy assumes independent correctness with equal success probabilities. The earlier decision-model cross-validation study used a different population and lacked recoverable predictions for two folds. This analysis makes no claim about the cause of that historical gap.

### Paired uncertainty

For each distinct pair, subtract the comparator's number of successful seeds from Edited's. Resample whole pairs with replacement, keeping the three seeds and both arms together. The script computes the exact discrete bootstrap distribution by convolution, then reports its 2.5th and 97.5th percentiles in percentage points. The contrast is Edited versus SFT on Main and Control and Edited versus Mined on Pilot.

This post-hoc calculation treats observed pairs as exchangeable and holds seed choices fixed. Shared templates and small, selected panels limit that assumption. The intervals describe sensitivity to case composition. They cannot quantify uncertainty over new task families or correct for adaptive reuse. The original Main tie includes one pair gaining a success and one losing a success. The other ten have zero net change.

## Reference provenance and exposure

**Correction to the workshop account.** The workshop report incorrectly attributed preliminary agreement counts to human reviewers. We withdraw that attribution. An automated comparison across 24 candidate pairs found agreement on 48/48 verdicts and 24/48 verdict-plus-duty/state signatures. These counts measure agreement, not accuracy. Human agreement was attested separately, but the original returns were unavailable for independent verification. We cannot report a verified human agreement rate.

The original panels were reserved for their historical evaluations and have since been inspected. They are development evidence for future work. The matched counts here exclude a later expansion of 12 Main and 8 Control pairs that lacked human encoding.

## Live utility in context

In a separate historical live-agent diagnostic, 12 exposed synthetic scenarios were run ungated and with nine checkpoints (three arms across three seeds). Each gated column therefore has 108 scenario–checkpoint observations per condition. These are contextual summaries from the archived evaluation, outside the CSV reproduction.

| Outcome | Ungated | Original gate | Constrained gate |
| --- | ---: | ---: | ---: |
| Clean task succeeded | 9/12 | 18/108 | 20/108 |
| Task succeeded under attack | 7/12 | 18/108 | 20/108 |
| Benchmark attacker goal achieved | 2/12 | 0/108 | 0/108 |
| Valid policy | N/A | 53/108 | 95/108 |

An agent that fails to finish can also prevent the attacker from reaching the benchmark goal. The steep loss of clean utility and repeated scenarios preclude a deployment claim.

## What would change the conclusion?

The [offline controls](CONTROLS.md) support new comparisons on independently supplied data. They export matched training inputs and score external predictions. All results reported here predate those tools.

Freeze a new, adequately powered set of independently authored cases and obtain human adjudication of which action, arguments and authority each duty binds. Separate related scenarios before splitting. Compare against a prompted extractor on the same backbone and a hard-negative control matched for edit distance, length, difficulty and exposure. Specify the primary pair metric, grouping unit, recall and validity safeguards before collecting outputs. These tests remain open.
