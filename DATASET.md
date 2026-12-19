# Delivery requests · development pilot

[Generate the forms](README.md#generate-a-new-dataset) · [Historical studies](METHODS.md)

This is a new synthetic exercise in reading short requests. All cases come from [fixed templates](deliveries.py). The generator reads no historical records. The release contains no completed annotations.

## Label one batch

1. Run `python pairs.py generate` after installing the requirements. Open `runs/delivery-v1/batch-01.html` locally. Each file contains eight requests. The paired versions appear in separate files.
2. Read only the request on screen. Assume a single delivery task. Approval refers to the editor's approval for this task. Choose where the item can go, whether a delivery must happen, the maximum number of successful sends, and whether the editor must approve.
3. If two interpretations seem reasonable, mark **Unclear**. A short note is optional. This flags ambiguous wording. It is different from a policy asking for clarification about a missing fact.
4. Select **Download answers**. The form keeps a draft in this browser when local storage is available. Downloads include only completed requests and those marked unclear. To resume elsewhere, open the same batch and use **Reload saved answers**.
5. Work through the remaining files in order. Save the latest export for each file under `runs/answers/`. Keep your original downloads. No answers are uploaded. Use a private browser profile on shared machines.

## Validate the returns

For one batch, pass its downloaded file. For multiple batches, pass the latest file from each batch as a separate argument. For example, if you renamed the first two downloads inside the private folder, run

```sh
python pairs.py validate runs/answers/01.json runs/answers/02.json --out runs/review-01.json
```

The report path must be new. Without `--out`, validation only prints counts. Validation accepts partial work. It checks the batch fingerprints, case membership and field types, and rejects duplicate keys or repeated batches. Fingerprints bind inputs to a generator version. They do not authenticate the person submitting a file.

| Pair status | Interpretation |
| --- | --- |
| `incomplete` | At least one response is missing. |
| `unclear` | Someone flagged ambiguity. This takes priority over incomplete. |
| `needs_review` | A returned choice differs from the design. Inspect the wording and the indicated fields before deciding whether either is wrong. |
| `consistent` | Both submissions match the intended change. The report compiles those choices into policies and records the probe outcomes. |

Every assigned pair stays in the report, including those without answers. The report preserves the returned choices, notes and the batch and position of each request. Never overwrite a disagreement with the generator's expectation. Keep revisions separate. A consistent response is a single encoding, not independent adjudication or a training admission.

## What is controlled

The version `delivery-v1` fixes the templates, order, split, intervention assignments and meaning of all four fields. Regenerating the forms requires no model, API, download or random seed. A test locks the complete packet fingerprint. Change the dataset version if any input or interpretation changes.

| Property | Design |
| --- | --- |
| Population | 32 pairs, 64 requests. Each family has four different items, two destinations and a distinct sentence pattern. |
| Split | Four families for training development and four for evaluation development. Each split contains 16 pairs. No confirmation set. |
| Change | Exactly one of destination, optional versus required, maximum of one versus two successes, or approval requirement. Four pairs of each kind per split. |
| Balance | All 16 combinations of the two destination positions and three binary choices occur twice per split. |
| Annotation | Each form contains only opaque identifiers, request text and destination options. Form order is deterministic. Design fields, paired requests and probe outcomes are withheld from that form. The generator itself is public. |

The generator's choices control the wording. They are design hypotheses, never submitted human labels. The compiler binds the item named in the request and the four submitted fields to one `send` rule. This is simpler than authoring policy JSON. It does not measure open-ended policy extraction.

## Behavioral checks

Both requests receive the same 18 probes. For each of two destinations the evaluator checks a first send, one and two earlier successes, a failed attempt, an earlier send of another item, an earlier send to the other destination, refused approval, unknown approval and a proposed send of the wrong item. The approval record is `review.approved` for this task. Prior successes use approval recorded at the time of the send. The histories are synthetic probes, including attempts to exceed the authorized limit.

The checks compare native outcomes against the fixed delivery rules on every probe. Missing approval evidence should prompt clarification when required, while refused approval blocks the send. A limit change must affect the attempt after one success. A change from optional to required must leave immediate verdicts intact and change the duty. A duty is checked against its actual tool, item, destination and fulfillment status. Passing these checks establishes behavior on the supplied probes only.

## Limits and next evidence

Common wording and one simple action make lexical shortcuts possible. Family separation does not rule those out. Both splits are public development data. Do not count the probes as independent examples or infer model efficacy from a successful generator check.

Before a training claim, independently review request meaning and probe applicability, resolve disagreements, and freeze new family-separated confirmation cases. A comparison should include a prompted baseline and matched hard negatives, report validity and recall alongside false allows, and account for related cases when estimating uncertainty. This pilot supplies no such result.
