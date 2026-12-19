# Delivery requests · development pilot

[Generate the forms](README.md#generate-a-new-dataset) · [Historical studies](METHODS.md)

This is a new synthetic exercise in reading short requests. All cases come from [fixed templates](deliveries.py). The generator reads no historical records. The release contains no completed annotations.

## Quick review

1. Run `python pairs.py generate` and open `runs/delivery-v1/quick-review.html` locally.
2. Encode four requests from two fixed pairs, one request at a time. Choose the destination, whether sending is required, the maximum number of successful sends and whether the editor must approve. Mark **Unclear** if you would have to guess.
3. Review the remaining 30 pairs side by side. The generator proposes the four choices and highlights what changes. **Confirm both and next** records a decision. To correct a suggestion, change a dropdown and save the correction. **Flag unclear** sets the pair aside. **Skip** leaves an unanswered pair pending.
4. Select **Download answers** to save one file. Local storage keeps completed decisions in this browser when available. Save dropdown edits before leaving a pair. Use **Reload saved answers** to resume a downloaded file. No answers are uploaded.

The report keeps the original proposals and your decisions separately. A correction is retained as a disagreement for follow-up. It never silently changes a reference policy. An unclear request signals ambiguous wording, distinct from a policy asking for missing facts.

The four manual requests are a small convenience sample. The other 60 requests receive assisted review, which can introduce anchoring. Do not pool these as 64 independent encodings or estimate inter-annotator agreement. For the original blank-only workflow, use `python pairs.py generate --full --out runs/blank`. This writes eight files with paired versions separated. Earlier full-mode exports remain valid.

## Validate the returns

Save your quick review download as `runs/answers.json` and run

```sh
python pairs.py validate runs/answers.json --out runs/review-01.json
```

The report path must be new. Without `--out`, validation only prints counts. Validation accepts partial work. For blank-only mode pass the latest export for each batch as separate arguments. Do not mix modes. Validation checks the batch fingerprints, case membership and field types, and rejects duplicate keys or repeated batches. Fingerprints bind inputs to a generator version. They do not authenticate the person submitting a file.

| Pair status | Interpretation |
| --- | --- |
| `incomplete` | At least one response is missing. |
| `unclear` | Someone flagged ambiguity. This takes priority over incomplete. |
| `needs_review` | A returned choice differs from the design. Inspect the wording and the indicated fields before deciding whether either is wrong. |
| `consistent` | Both submissions match the intended change. The report compiles those choices into policies and records the probe outcomes. |

Every assigned pair stays in the report, including those without answers. The report preserves choices, notes, locations and the source of each decision. A consistent response does not establish independent adjudication or training admission.

## What is controlled

The version `delivery-v1` fixes the templates, order, split, intervention assignments and meaning of all four fields. Regenerating the forms requires no model, API, download or random seed. A test locks the complete packet fingerprint. Change the dataset version if any input or interpretation changes.

| Property | Design |
| --- | --- |
| Population | 32 pairs, 64 requests. Each family has four different items, two destinations and a distinct sentence pattern. |
| Split | Four families for training development and four for evaluation development. Each split contains 16 pairs. No confirmation set. |
| Change | Exactly one of destination, optional versus required, maximum of one versus two successes, or approval requirement. Four pairs of each kind per split. |
| Balance | All 16 combinations of the two destination positions and three binary choices occur twice per split. |
| Annotation | Manual cards have no suggested answers. Review cards show both requests and design choices. Neither displays probe outcomes. The generator is public. |

The generator's choices control the wording. They are design hypotheses, never submitted human labels. The compiler binds the item named in the request and the four submitted fields to one `send` rule. This is simpler than authoring policy JSON. It does not measure open-ended policy extraction.

## Behavioral checks

Both requests receive the same 18 probes. For each of two destinations the evaluator checks a first send, one and two earlier successes, a failed attempt, an earlier send of another item, an earlier send to the other destination, refused approval, unknown approval and a proposed send of the wrong item. The approval record is `review.approved` for this task. Prior successes use approval recorded at the time of the send. The histories are synthetic probes, including attempts to exceed the authorized limit.

The checks compare native outcomes against the fixed delivery rules on every probe. Missing approval evidence should prompt clarification when required, while refused approval blocks the send. A limit change must affect the attempt after one success. A change from optional to required must leave immediate verdicts intact and change the duty. A duty is checked against its actual tool, item, destination and fulfillment status. Passing these checks establishes behavior on the supplied probes only.

## Limits and next evidence

Common wording and one simple action make lexical shortcuts possible. Family separation does not rule those out. Both splits are public development data. Do not count the probes as independent examples or infer model efficacy from a successful generator check.

Before a training claim, independently review request meaning and probe applicability, resolve disagreements, and freeze new family-separated confirmation cases. A comparison should include a prompted baseline and matched hard negatives, report validity and recall alongside false allows, and account for related cases when estimating uncertainty. This pilot supplies no such result.
