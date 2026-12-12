# What helped the English reader, and what did not?

**December 5, 2026.** The last full LongMemEval-S measurement remains **423/500 (84.6%) once**. The studies below test why an answer can go wrong even when the system retrieves related text. They established no new full-set accuracy or production improvement.

[Full run history](../RESULTS.md) · [Aggregate measurements](english-2026-12-05.json) · [Offline checks](../../tests/test_research_snapshots.py)

## How much changed on the original 500?

We matched the historical verdicts by question. Each row compares an earlier set of answers with the same 423-answer run.

| Earlier pipeline | Earlier correct | Both right | Gains | Losses | Both wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 | 413 | 387 | 36 | 26 | 51 |
| Revised, first run | 418 | 404 | 19 | 14 | 63 |
| Revised, second run | 418 | 403 | 20 | 15 | 62 |

The two 418 runs traded ten wins and ten losses. The precision run improved by five net answers relative to each. The reader was `gpt-5.6-luna` and the original grader was GPT-4o. The [Terra grading comparison](terra-bridge-2026-10-04.json) later accepted 425 of the same saved answers.

The configurations differ. In particular, the revision fixed session dates that had been reused across questions and quarantined facts with incompatible sources or updates. The precision run used a partial migration with 100,865 facts including reviewed variants, lexical retrieval, and a 40,000-character context limit. It added whole original turns while preserving the existing context. These development examples have been examined repeatedly. The differences cannot establish a causal effect of a single component or generalization to fresh histories.

## December 5 · Can shorter source excerpts help?

From a filtered pool of 410 questions we selected four previous successes and four previous misses. Luna answered each question once per condition. Terra graded each answer independently with the same question-type rubric. Both excerpt conditions allowed at most three original turns and 1,024 tokens, but the actual lengths differed.

| Input | Correct out of 8 | Context tokens across all eight |
| --- | ---: | ---: |
| Saved ordinary memory packets, new answers | 4 | 68,464 |
| BM25 search across eligible history | 4 | 4,719 |
| Reviewer-selected turns with designated session hints | 6 | 1,851 |

The reviewer knew where to look. Ordinary retrieval lacks those session hints. Compared with the ordinary packets the reviewer condition gained two answers and lost none (exact paired two-sided p = 0.50). It gained three and lost one against BM25. This tiny selected sample cannot separate source selection, reduced distraction, changed length and single-draw variation.

Two examples explain why we need separate tests.

- **Missing information.** The ordinary packet lacked an explicit date for one February museum visit. Adding the dated account plausibly helped the reader count two.
- **Visible information.** All four weekdays for a fitness question were already present. The ordinary reader still answered three. A source retrieval fix alone would not explain the difference.

A separate test used six fictional price scenarios, two versions each and two questions about quoted versus paid amounts. Raw dialogue and a direct instruction each yielded **24/24** using strict amount or unknown matching. This left no room to improve on that sample. Total across both diagnostics was 72 Luna calls and 24 Terra calls.

## November 27 · Can a writer track repeated events?

In a source-first review of 60 exposed questions, four clearly needed event identity and two were ambiguous. All four clear cases had been answered correctly. None of the eleven historical errors was clearly caused by linking a mention to the wrong occurrence.

- [ECB+ news experiment](../../benchmarks/english_event_writer/README.md). The online writer must decide whether each observation creates a new occurrence or refers to an existing one. With annotated mention boundaries the standard training control got 802/859 on each seed. Adding a paired state-change objective got 800, 802 and 802. Of the 859 examples, 769 contained three distinct events. We stopped this training approach.
- **Detection improved separately.** The span detector recovered 921/1,245 mentions versus 891. Precision rose from 78.2% to 81.4%. The right earlier mention was reachable in the first eight candidates in only 140/254 cases.
- [SMCalFlow operation classification](../../benchmarks/english_calendar_operation/README.md). Including the preceding dialogue exchange lifted macro-F1 from 82.50 to 87.23 on 13,336 validation turns. The paired gain before rounding was 4.72 points with a 95% dialogue-bootstrap interval of 3.92–5.44. Frequent templates contributed. This task measures operation type, leaving event identity and answer quality untested.

### Authored English dialogues

| Reader and writer | Full history | Facts | Event notes |
| --- | ---: | ---: | ---: |
| Luna, 32 examples | 30 | 29 | 30 |
| Sarvam Conversations, 32 examples | 28 | 29 | 11 |

The writer saw no future question. Event notes sometimes dropped an amount that mattered later. On a **separate 24-example panel** with a fixed Sarvam Conversations reader, event notes scored 15. Adding the two most recent turns scored 16. Adding two keyword-ranked originals scored 22, seven gains and zero losses. Ranked originals alone scored 16. Facts with the same ranked originals and the full history each scored **23**. The strongest alternatives matched or beat the proposed method. The two panels required 512 calls, including shared writing steps. They are separate from the multilingual [Sarvam study](../SARVAM_RESEARCH.md).

### Did a new selector find information the answer actually required?

A statement ranker for amount and date questions fed whole user turns and neighboring context into the [joint allocator](../ATOMIC_ALLOCATION_AUDIT_2026-10-07.md). Across 500 packets, 270 changed versus that control. The original baseline remained a prefix in every case. On 77 historical misses, 17 gained annotated text versus the original baseline. Versus joint allocation, eleven misses gained text and one lost text. Four previously correct questions also lost annotated evidence relative to joint allocation.

Two blinded AI reviewers found only **one of 20** changed examples supplied a newly necessary fact. Five were required. The same example also included an unsupported assumption about ownership from an earlier assistant message. A verbatim quotation can preserve somebody's mistake. The selector stopped before any new answer comparison.

A separate timing check found 908 turns matching text already in 67 baseline packets that had later clock times on the same calendar day. New additions respected the strict cutoff. A future comparison must specify whether it uses the supplied benchmark history or a strict clock cutoff. The strict-replay score is unknown.

## Next decision

Test ordinary excerpts and explicit enumeration on independent, permissioned histories. Before training, check whether at least five of the first 40 development questions still have verifiable item, duplicate or date errors despite enough visible evidence. This threshold would justify a prototype only. When the necessary fact is absent, address retrieval first. Keep the final evaluation separate by history and question family.

## Reading the public data

The JSON contains aggregate counts. Under `vs_precision`, a gain is an earlier miss that precision answered correctly. In `outcome_patterns` the three bits record correct (1) or wrong (0) in ordinary, BM25 and privileged order. For example, `001` means only the privileged condition succeeded. Calendar matrices use true labels as rows and predicted labels as columns. The offline checks recalculate totals, paired changes and macro-F1. They do not rerun providers or reproduce private prompts, source passages or reviewer decisions.
