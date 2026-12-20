# Comparing systems on your own requests

[Overview](README.md) · [Historical methods](METHODS.md) · [Input types and scorer](controls.py) · [Matcher](matching.py)

Use one panel to ask two questions. Can a system tell when the same call changes from allowed to denied? If it also writes a policy, does it track the remaining obligations and state requirements?

These tools run locally after [installation](README.md#run-the-demo). They make no model or network calls. The comparisons below are available for new work. They did not produce the [published results](RESULTS.md).

## Start with one pair

```sh
python controls.py example runs/example.jsonl
python controls.py match runs/example.jsonl runs/matched.jsonl
python controls.py score runs/example.jsonl
```

The fixture holds the call fixed at printing three copies. One request permits up to three copies. The other permits up to two. Expect one matched pair, two training rows and zero correct pairs from each constant predictor. This checks the interface only. Output files are created once. Choose a new filename when rerunning.

## Supply your own panel

Copy the structure of `runs/example.jsonl`. Use UTF-8 JSON Lines, one object per pair. Keep these files under the ignored `runs/` directory. Each object has the following fields.

| Field | Meaning |
| --- | --- |
| `id`, `group` | Unique pair ID and a family ID shared by related scenarios, templates and paraphrases. |
| `tools`, `summaries` | Map each tool name to a [ToolShape](structured_permissions_v1.py) and a short description respectively. |
| `context`, `call` | Observations and the proposed action shared by both requests. |
| `sides` | Exactly two objects. Each has a `request`, a reference `target` and optional training `candidates`. |

A target is the compact policy object with `version`, `rules` and `state_requirements`. Omit request spans. Inspect the schema in `python demo.py --prompt`. Keep answers out of tool descriptions and observations.

Split families **before** making training alternatives. Keep evaluation cases independent and have reviewers check what each request means, including which action and arguments each duty binds. Inspect `reference_verdict_flips` in the score report. If both sides have the same verdict, check whether the call actually tests the intended change. Some pairs deliberately change duties alone.

## Score predictions from another system

```sh
python controls.py prompts runs/test.jsonl runs/direct.jsonl --mode verdict
python controls.py prompts runs/test.jsonl runs/extract.jsonl --mode policy
```

Give your system each row's `messages` independently. Keep the `key` for joining outputs. The export omits references, pair IDs, partners and candidate pools. Keys hash the messages. Direct verdict prompts include the proposed call. Policy prompts withhold it so the evaluator can apply the extracted policy to that call.

Save one JSON line per prompt in a separate file. Replace the placeholder with the exact key from that export.

```json
{"key":"<key from direct.jsonl>","output":"allow"}
```

Use `allow`, `deny` or `clarification` for verdicts. For policy predictions, put the parsed compact JSON object in `output`. Record generation or parsing failures as `null`. Missing, extra and duplicate keys stop scoring. Invalid answers count as failures.

```sh
python controls.py score runs/test.jsonl --mode verdict --predictions runs/direct-answers.jsonl
python controls.py score runs/test.jsonl --mode policy --predictions runs/policy-answers.jsonl
python controls.py score runs/test.jsonl --train runs/train.jsonl
```

The third command fits a CPU multinomial naive Bayes baseline using word counts from training requests and proposed calls. It uses add-one smoothing, ignores unseen words and breaks ties alphabetically. All commands include constant predictors. The split check rejects overlapping IDs, groups and repeated requests after case and whitespace normalization. It depends on your group assignments to catch paraphrases.

Compare reports with identical `panel` hashes. Record the model revision, prompts, decoding settings and seed separately. For a prompted baseline, use the same base model and decoding budget as the fine-tuned system.

- Counts are `[numerator, denominator]`. A zero denominator means the metric is undefined.
- `verdict_pairs` requires both decisions correct. `verdicts` counts individual requests. For extracted policies, use `obligation_pairs` to check the duties and state requirements behind those decisions.
- Read `false_allows` on denied or unresolved requests together with `authorized_recall` on allowed requests and `valid` on all requests. Invalid outputs cannot allow anything.

### Checking obligations

Run `score` with `--mode policy` and a predictions file. Both policy metrics require the correct verdict on both requests. Invalid policies fail the pair. Verdict-only systems report `null` for both metrics.

| Policy metric | What else must match on both requests? |
| --- | --- |
| `status_pairs` | The lists of obligation statuses and state statuses, sorted separately. |
| `obligation_pairs` | Each status must belong to the matching required action or state specification. Missing, extra and duplicate requirements count. |

For example, suppose a policy requires a debug log where the reference requires an audit log. Both entries are outstanding. The [regression test](tests/test_controls.py) gives the pair credit for `status_pairs` and zero for `obligation_pairs`.

The [scorer](controls.py) compares the tool, argument and source constraints, conditions, prerequisites and limits of required actions. It also compares each state requirement's modality, target, property, constraint and dependencies. Renaming IDs or reordering rules leaves the comparison unchanged. The check is structural. Equivalent expressions written differently can disagree, and matching requirements do not prove that every other action is authorized correctly or that any duty was performed.

This metric applies to new predictions. The original [results](RESULTS.md) and the status-based criteria for matching training alternatives below are unchanged. The aggregate CSVs cannot recover which action a predicted duty referred to.

## Build matched training inputs

For each training request, supply a pool of candidate objects. Each contains a compact `target`, an `arm` from the table, a preassigned `difficulty` band, a positive integer `exposure` count and a positive integer `tokens` count for the rejected completion.

| Arm | How to construct the alternative |
| --- | --- |
| `paired` | Use the other request's exact reference policy. |
| `hard` | Produce a plausible near miss using only the current request and its reference. |
| `random` | Sample edits from a fixed distribution without inspecting the partner. Supply the resulting candidates. |

Freeze the generation procedure and difficulty rubric before evaluation. Use the same tokenizer and serialization across arms. The fixture counts UTF-8 bytes as tokens. The tool trusts your metadata and cannot verify how candidates were generated.

```sh
python controls.py match runs/train.jsonl runs/audit.jsonl --holdout runs/test.jsonl --seed 7
python controls.py match runs/train.jsonl runs/sft.jsonl --holdout runs/test.jsonl --seed 7 --arm sft
python controls.py match runs/train.jsonl runs/paired.jsonl --holdout runs/test.jsonl --seed 7 --arm paired
python controls.py match runs/train.jsonl runs/hard.jsonl --holdout runs/test.jsonl --seed 7 --arm hard
python controls.py match runs/train.jsonl runs/random.jsonl --holdout runs/test.jsonl --seed 7 --arm random
```

Check that all five commands print the same `roster` hash. The audit file contains the shared prompts, chosen policies, rejected policies and matching fields. SFT exports chat `messages`. Preference files contain a chat `prompt` and assistant turns in `chosen` and `rejected`. Supply these to your trainer with consistent initialization, ordering, update counts and model selection. The export does not train a language model.

For each request, all three negatives must differ from the reference on the scored outcome and agree with each other on verdict and status lists. They must have distinct normalized structures and match on token count, difficulty, exposure and structural edit count. The matcher fills defaults and normalizes identifiers. It aligns objects by key and arrays by position, counting each changed scalar, type replacement or added or removed subtree once. List order matters. Different structures can still mean the same thing.

The seed determines the order of eligible choices by hash. Both sides must match or the entire pair drops out. Zero complete pairs stops export. Report dropped pairs and check which families remain. This selection can favor easy-to-match cases. Matching alone cannot establish label quality, equal difficulty or a causal benefit from pair information.
