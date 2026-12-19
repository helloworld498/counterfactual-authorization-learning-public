# Aggregate data

[Analysis code](../analyze.py) · [Report](../RESULTS.md) · [Methods](../METHODS.md)

Each CSV contains counts. No example IDs, requests, tool traces or model completions are needed to recompute the tables. The exports were checked against archived scores before release. That check required private records. Readers can verify the arithmetic from these files but cannot audit the individual labels or rerun generation.

| File | Unit | Contents |
| --- | --- | --- |
| [matched.csv](matched.csv) | One panel, decoder, training arm and seed | 48 rows covering 960 request evaluations. Both pair counts and a verdict confusion matrix. |
| [roster.csv](roster.csv) | One unordered combination of reference verdicts within a panel | Frequencies among distinct pairs, counted once across all seeds, arms and decoders. |
| [changes.csv](changes.csv) | One change value per panel and decoder | Histogram of Edited minus SFT successes per pair across three seeds, using bounded signatures. |
| [pilot.csv](pilot.csv) | One mechanism and training arm | Nine rows pooled across three seeds. These cover 216 policies and 1,440 probe evaluations. |
| [pilot_changes.csv](pilot_changes.csv) | One change value | Histogram of Edited minus Mined successes per pair across three seeds, using verdicts. |

### Matched columns

`strict_pairs` counts pairs matching both bounded signatures. `verdict_pairs` counts pairs matching both verdicts. These joint outcomes cannot be recovered from marginal confusion counts alone.

The first letter of each two-letter column is the reference verdict, the second is the prediction. **A** means Allow, **D** Deny, **Q** Ask and **I** invalid. For example, `QA` counts clarifications incorrectly allowed. False allows are `DA + QA`. A row covers 24 Main or 16 Control requests.

### Pilot columns

Each row has four unique pairs evaluated with three seeds, giving 12 pair evaluations and 24 policies. `authorized_*` contains predictions on Allow references. `other_*` combines Deny and Ask references. The suffix is the prediction. `valid_policies` counts valid generated policies once per request and seed. `verdict_pairs` counts complete successes over every assigned probe.

### Change histograms

`delta` ranges from −3 to +3. `pairs` counts distinct pairs with that change in successful seeds. A zero can include different outcomes in individual seeds. No row links an outcome to an identifiable case.

### Source scope

Matched counts derive from the corrected three-seed evaluation of the original Main and Control panels under both decoders. The source metric export has SHA-256 `a6b3f1629e4f8aa0c693ebcd027c1b71f30487bce8484c3a309d7792c0f9275d`. The Pilot probe export has SHA-256 `0c694c0b50e31394857cfeccba3b91a4b5520254ddb2393f646500057efafcaa`. These identify private inputs for provenance. They are not checksums of the public CSVs.

The evaluator preserves the research implementation of `structured-permissions-v1`. The extraction contract changes only the module import to run from a standalone directory. The synthetic demo is new and was never part of a scored panel.
