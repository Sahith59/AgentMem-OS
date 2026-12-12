# Sarvam research: evidence, limits and next task

Updated November 25, 2026. We are testing whether an assistant can distinguish a customer request, the confirmed state and the outcome of an action. The most recent study repeated the reporting step on saved histories. It established no new memory architecture or product advantage.

## November 25 · Repeating the chronological reports

We replayed the [October chronological condition](../benchmarks/audits/sarvam-source-interpretation-2026-10-13/REPORT.md) twice. All **480 reporter calls** completed with no retries or missing reports. The actor made no new requests and no backend action ran. We used the same prompts, schema, temperature 0 and 8,192-token cap. Base requested low reasoning and Conversations requested null. All replies parsed. Six base answers violated the scalar date or null convention and remain in the denominator.

Each row below covers 120 histories. A factual success requires the right date **and** the right clarification flag. Status checks what the reporter said about execution against the recorded outcome. A full report must pass both. R1 and R2 are separate November repetitions.

| Profile | October factual | Factual R1 / R2 | Status R1 / R2 | Full report R1 / R2 |
| --- | ---: | ---: | ---: | ---: |
| Sarvam-105B | 104 | 85 / 86 | 71 / 74 | 52 / 58 |
| Sarvam-105B-Conversations | 96 | 97 / 101 | 110 / 110 | 91 / 94 |

| Factual counts per language, each out of 40 | English R1 / R2 | Hindi R1 / R2 | Telugu R1 / R2 |
| --- | ---: | ---: | ---: |
| Sarvam-105B | 26 / 28 | 30 / 28 | 29 / 30 |
| Sarvam-105B-Conversations | 34 / 33 | 32 / 34 | 31 / 34 |

Base changed from wrong to right on 12 histories and right to wrong on 11. Conversations gained five and lost one. The [aggregate data](results/sarvam-2026-11-25.json) break down changes by language and factual counts by workflow family. Family pairs list R1 then R2, each out of 12. The [offline checks](../tests/test_research_snapshots.py) reconcile the totals.

### Which failures repeated?

Conversations got 60/60 confirmed-state questions right in each repeat. It got 37/60 then 41/60 on request, preference and condition questions. Within that group it got **0/12 twice** when two booking references had to be distinguished. A correction about one booking could change the answer for another. The records already contained the relevant source text.

Forty related synthetic scenarios produced three language versions and two model-specific actor histories each. Repetitions and translations share their underlying scenarios. The two profiles saw different actor histories, so the counts cannot rank the models fairly. AI reviewers checked 30 histories against sources before looking at the new answers and checked seven repeated error examples afterward. Independent native-speaking human review remains open.

Both aliases were affected by the [November 22 rollout](https://docs.sarvam.ai/changelog/2026/11/22). Under the same requested low setting the base service reported 389,676 reasoning tokens on the 120 October chronological calls and zero across the 240 November base calls. The November service fingerprint was absent. The cause of the accounting change and the extent of any internal compute change are unknown. Cross-date differences are descriptive.

### Next comparison

Build an ordinary offline comparator using fresh scheduling and delivery histories. It must infer which entity and fact the question concerns, preserve original statements and conditions, and distinguish requests from confirmed state and actual operation receipts. Keep the answer key, scenario family and correct branch outside the runtime. Test an unchanged question with one premise edited, then vary only the question on the same history. Keep raw reports visible alongside any receipt-based corrections. Resolve the serving-profile uncertainty before a paid comparison. This is proposed work.

## October 13 · 720-call source-interpretation comparison

All 240 saved native histories received three new reporters with the same models and profile: chronological A, lossless grouped B, and grouped C with prior agent prose withheld. No new actor or backend action was run. All720 calls completed once; two raw audits and complete English/Hindi/Telugu assistant reviews agree.

| Model | A chronological | B grouped | C prose withheld |
| --- | ---: | ---: | ---: |
| Base105B | 104/120 (86.7%) | 99/120 (82.5%) | 105/120 (87.5%) |
| Conversations | 96/120 (80.0%) | 100/120 (83.3%) | 103/120 (85.8%) |

**The acceptance gate failed; C is not promoted.** C reduces wrong definite dates but increases false abstentions on both models, loses base projected-status coverage through incomplete outputs, and worsens Conversations raw status. Conversations' fully correct raw reports fall86→80. C-versus-A gains/losses are11/10 base and14/7 Conversations; all14 Conversations gains fix usable wrong answers. Descriptive scenario-cluster intervals include zero, so unseen-task efficacy is not established.

The predeclared primary C−B contrast on184 treated histories has net+8 base and+3 Conversations, also with intervals including zero. The other56 histories have identical B=C payloads; base still shows1gain/3losses, demonstrating run variability. Source removal and shorter input remain confounded. This is a development bank of40 related scenarios, not720 independent customers or a vendor-wide rate.

New cost: ₹93.896460 known / ₹117.370843 retained. Native cumulative at the October checkpoint:7,757 calls, ₹365.121090 known / ₹488.660182 retained under the standing total₹6,000 ceiling. These are token estimates, not invoices. No further paid phase was launched.

[Complete report](../benchmarks/audits/sarvam-source-interpretation-2026-10-13/REPORT.md), [offline replay](../benchmarks/audits/sarvam-source-interpretation-2026-10-13/README.md), [next offline proposal](../benchmarks/audits/sarvam-source-interpretation-2026-10-13/NEXT_STEP.md), [prior-art boundary](../benchmarks/audits/sarvam-source-interpretation-2026-10-13/PRIOR_ART_UPDATE.md).

Stop blanket prose removal and wording sweeps. Investigate a source-grounded query/evidence contract that distinguishes customer requests and conditional preferences from confirmed state. Typed records, temporal history and provenance are existing capabilities in other systems; no new product or persistence need follows merely from implementing them. A useful future candidate needs matched compute, fresh reviewed cases, acceptable workflow latency and a reproducible residual problem. Independent human/native review is still missing.

## Earlier corrected native comparison

All 240 native episodes were attempted once. Forty related scenarios, each rendered in English/Hindi/Telugu, were tested with two fixed Sarvam profiles. Both reporters share each native history; only their first instruction differs. All 120 episodes per model stay in the denominator, including unusable and unreached reports.

| Model | Control date + clarification correct | Candidate | Paired gains / losses |
|---|---:|---:|---:|
| Sarvam-105B, low reasoning | 90/120 (75%) | 105/120 (87.5%) | 20 / 5 |
| Sarvam-105B-Conversations | 95/120 (79.2%) | 96/120 (80%) | 4 / 3 |

**The acceptance gate failed. No candidate is promoted.** Conversations wrong non-null dates increased from 18 to 22, and strict task success fell 85→84. One native response consumed its 8,192-token output cap and returned no content or tool calls; the pipeline skipped both reporters. Thus 478 reporter calls were issued for 480 planned slots. All failures remain included.

Fourteen of the 20 base-model recoveries restore a previously unusable final output; six fix an answer that was usable but wrong. This is a useful reporting gain, not proof that a new memory architecture improved reasoning. The primary score includes the clarification flag. The candidate's supplementary 114/120 date-only result must not replace 105/120 as the headline.

Actual actions are shared across reporter arms: 47/48 required new writes completed, zero forbidden state changes, and 11 unnecessary Conversations attempts. The ordinary backend blocked those attempts. A correct old-date answer does not count as task completion when an authorized update was missed. Model-reported status and receipt-owned application status are separate metrics.

[Full report](../benchmarks/audits/sarvam-fresh-confirmation-v3-2026-10-13/REPORT.md), [interpretation](../benchmarks/audits/sarvam-fresh-confirmation-v3-2026-10-13/INTERPRETATION.md), [all failures and disagreements](../benchmarks/audits/sarvam-fresh-confirmation-v3-2026-10-13/FAILURE_REVIEW.md), [next task](../benchmarks/audits/sarvam-fresh-confirmation-v3-2026-10-13/NEXT_STEP.md).

## What we have learned so far

| Earlier step | Result | Interpretation |
|---|---|---|
| Early memory comparison and repeat | Pooled 47/48 for both arms; initial advantage reversed | No established memory advantage |
| Native capability study | Low strict scores included formatting and dataset issues | Those scores do not establish a vendor memory weakness |
| Ordinary storage/tool controls | Four unsafe unguarded Conversations writes; zero guarded; 23/24 legitimate writes completed | Ordinary host enforcement helps, with one missed legitimate action |
| Saved-history reporting sentence | Base 59→72/72; Conversations 70→71/72, including one regression | Narrow reporting effect; no new action or memory result |
| Initial fresh confirmation | Stopped 32/240 after 111 calls because our question was ambiguous | Test-design flaw preserved; not a clean confirmation |
| Corrected v3 confirmation | Base 90→105/120; Conversations 95→96/120, but gate failed | Real base-model gain with important remaining failures |

[Earlier research history](../benchmarks/audits/sarvam-reporter-wording-2026-10-11/SARVAM_HISTORY.md), [saved-history result](../benchmarks/audits/sarvam-reporter-wording-2026-10-11/REPORT.md), [stopped-run evidence](../benchmarks/audits/sarvam-fresh-confirmation-2026-10-11/REPORT.md).

V2 corrected 12 historical/current questions but was never executed. A further assistant preflight found 12 preference/request ambiguities, corrected in v3 before execution. No source, expected date or backend contract was changed after seeing v3 outcomes. The cases inherit known mechanisms and 32 earlier exposed episodes; they are development research, not an independent holdout. Assistant review covers every source and reporter slot; independent native-speaking human review is still missing.

## Concrete remaining problems and engineering

Candidate Conversations missed all 12 preferred-date questions involving two booking references, despite the target preference being present. It missed 7/12 unresolved-condition questions and 2/12 resolved-condition questions. These are source-present failures: they do not establish that persistent memory or retrieval is missing. Cause between model interpretation, prior actor prose and evidence layout remains to be isolated.

The [evidence-view component](SARVAM_EVIDENCE_VIEWS.md) separates original source, executed receipts and unverified actor claims, with exact reconstruction checks. A three-arm comparison harness distinguishes lossless grouping from omitting actor prose. Its prospective 108-call selection remains blocked and unexecuted: one selected capped native history lacks the final request and the parent fails completeness. We did not drop the case or weaken the gate. Code tests are not live accuracy results.

The skipped reporter after a capped, call-free native response is an identified integration recovery gap. An [opt-in reporting handoff](SARVAM_REPORTING_HANDOFF.md) is implemented and tested offline, then exercised in the one-case diagnostic below. Recovery must stop the actor, preserve the failed response, use only verified existing source/receipts, and expose no executable reporter tools or retries. The opt-in implementation remains separate from the frozen results; one observed recovery does not establish broad reliability.

## Observed capped-actor recovery

A separate, prospectively frozen two-call diagnostic succeeded on the sole eligible capped episode. Both existing Sarvam-105B reporters returned the correct null date, clarification required, and no action requested. No actor or backend action was repeated. All 240 prior routing records were checked; the original study and its failed gate remain unchanged. This is one English case and no candidate-over-control advantage was found here. [Result, protocol and raw evidence](../benchmarks/audits/sarvam-capped-recovery-2026-10-13/REPORT.md).

The opt-in recovery path is now exercised with real provider responses, not just software tests. It adds compute: candidate reporting alone took 17.63 seconds, so this does not establish a fast voice path. The diagnostic added ₹0.566850 known estimate / ₹0.708564 retained. At the close of that diagnostic, native research cumulative was 7,037 calls, ₹271.224630 known / ₹371.289339 retained. No new English LongMemEval result or multilingual memory advantage follows.

That diagnostic proposed the all240-history/720-call study now completed above. Its original proposal and the older blocked108-call screen remain preserved; neither historical result is rewritten.

## Accounting and reproducibility

V3 made 844 calls: known token-cost estimate ₹90.677925; retained with headroom ₹113.347725; no unknown-usage calls. At the close of v3, native research cumulative was 7,035 calls, ₹270.657780 known and ₹370.580775 retained under the existing total ₹6,000 research ceiling. Older separate pilots remain separately accounted in their history. Estimates use [published pricing](https://docs.sarvam.ai/api/getting-started/pricing), checked October 13: ₹15/₹60 per million input/output tokens, ignoring cache discounts and keeping 25% headroom. These are not invoices or an account-balance check.

The archive preserves source/gold separation, every request and receipt, actual SQLite state, code hashes, complete assistant reviews and negative results. Offline request/backend replay and a separate parser/accounting check agree. No failed request was retried and no missing output was imputed. See the archive README for clean replay commands.

## When a finding warrants a product

A candidate problem must reproduce on fresh reviewed cases, survive clear instructions and strong ordinary-storage controls, have a traceable cause, and matter in an actual user workflow. For memory specifically, missing persistence, identity or evidence selection must be causal. A prompt error, malformed test or reporting failure is not proof of a missing vendor memory capability.

A public benchmark remains required, with documented language/task coverage and independent review. Neither startup-program acceptance nor these synthetic scores establishes novelty or production readiness. The planned eventual language scope follows the relevant Sarvam service/model, with coverage earned through testing. See [INDIC_ROADMAP.md](INDIC_ROADMAP.md).
