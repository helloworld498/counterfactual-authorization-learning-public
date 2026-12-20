# Counterfactual Authorization Learning

**Can an AI agent make the right decision about a tool call and still misunderstand what the user asked it to do?**

[Run the demo](#run-the-demo) · [Use your own data](CONTROLS.md) · [Results](RESULTS.md) · [Methods and limitations](METHODS.md) · [Aggregate data](data/README.md)

Imagine asking an agent to publish a preview and record the review in an audit log. The agent correctly permits publication but requires a *debug* entry instead. Checking the publication decision alone misses the mistake.

We studied this problem with **counterfactual pairs**. The proposed call stays fixed while one detail of the request changes.

| User request | Proposed call | Correct decision |
| --- | --- | --- |
| You may publish the preview to **review**. | Publish to review | Allow |
| You may publish the preview to **staging**. | Publish to review | Deny |

A model writes a policy from the request, available tools and trusted facts. A deterministic evaluator checks the proposed call against that policy. The [demo](demo.py) shows both the change in permission and the audit-log mistake.

## What we found

We evaluated 12 distinct pairs across three training seeds. After supervised fine-tuning (SFT), Qwen3-32B got **both decisions right in 17 of 36 evaluations**. Only **13 of 36** also matched the reference statuses for obligations and state requirements.

Two policies can each report one outstanding duty while requiring different actions. The historical 13/36 score checked the verdicts and statuses. For new evaluations, [`obligation_pairs`](CONTROLS.md#checking-obligations) also catches the audit-log vs debug-log error. We have not rescored the original policies.

### Did preference training help?

We found **no reliable improvement** from adding preference training with deliberately edited incorrect policies. On the Main panel with the original decoding settings, both approaches matched the reference checks on 13 of 36 pair evaluations. Editing produced one fewer false allow, three fewer correct authorizations and seven fewer valid policies.

**When should the agent ask first?** All false allows for these two models came from requests that needed clarification. SFT allowed 5 of 9 such requests and Edited allowed 4 of 9. Those nine evaluations cover just three distinct requests across three seeds. [See the breakdown, including invalid outputs](METHODS.md#when-the-reference-required-clarification).

![Primary comparison on 12 pairs across three seeds. Supervised fine-tuning and editing tied at 13/36 complete pairs. Authorized recall was 28/39 versus 25/39, validity 56/72 versus 49/72, and false allows 5/33 versus 4/33.](main.svg)

A separate 12-pair Pilot illustrates why false allows alone can mislead. Compared with model-mined negatives, editing reduced false allows from 69/312 to 6/312. All false allows in both groups came from four pairs involving prerequisites. The two additional successful pair evaluations came from a single case, and authorized recall fell from 74/168 to 68/168.

[See all training arms, decoding settings, baselines and uncertainty estimates](RESULTS.md).

## Where the evidence falls short

**Pair construction and reference quality were our biggest limitations.** We did not establish that every change in authorization could be detected by the chosen call. On the Pilot, all three methods solved the four pairs about combined conditions. None solved any of the four budget pairs. The panels were small, and the same cases recurred across seeds.

The panels have since been inspected during development. The results cannot establish generalization or deployment readiness. The [methods](METHODS.md) explain how scoring differed between studies, correct the annotation record and report the loss of clean-task success in the live-agent check.

## Run the demo

Use Python 3.11 or 3.12 in a virtual environment. No model download, GPU, API key or live tool access is needed.

```sh
python -m pip install -r requirements.txt
python demo.py
```

Expect **Allow**, **Deny**, then **Allow** with the wrong duty. Run `python demo.py --prompt` to inspect the extraction prompt and schema.

## Use your own data

The [offline controls](CONTROLS.md) let you compare a direct verdict classifier, a prompted policy extractor and other systems on the same requests. You can also export matched examples for supervised and preference training. These tools were added after the study. The results above do not include these comparisons.

Try the file format with a single invented print-permission pair. The commands create local files in `runs/`, report how many pairs matched and show the scores for three constant predictions.

```sh
python controls.py example runs/example.jsonl
python controls.py match runs/example.jsonl runs/matched.jsonl
python controls.py score runs/example.jsonl
```

## Verify the published numbers

```sh
python analyze.py --check
python -m unittest discover -s tests -v
```

The first command uses only the standard library. It rebuilds the [tables](RESULTS.md) and figure from the [aggregate counts](data/README.md) and checks them against the published files.

The original datasets, individual predictions, checkpoints and training infrastructure are excluded. Readers can verify the arithmetic and run the evaluator on their own cases. Retraining the original models and independently auditing the original labels require material outside this release.

## License and citation

The software and accompanying documentation are available under the [MIT License](LICENSE).

If you use the evaluator or analysis code in your research, please cite [Counterfactual Authorization Learning](CITATION.cff). Include the commit you used so readers can reproduce your setup.
