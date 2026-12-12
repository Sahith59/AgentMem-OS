# English benchmark results and history

**December 5, 2026 · Last full result remains 423/500 (84.6%) once.**
The [November and December studies](results/ENGLISH_RESEARCH_2026-12-05.md)
tested event writing, source selection and counting. The ordinary and BM25
conditions each got 4/8 in a small selected diagnostic. Luna got 6/8 with excerpts chosen by a reviewer
who had source session hints. No new full run was performed.
[Aggregate counts](results/english-2026-12-05.json) include the paired wins
and losses from the historical runs.

Historical rows below come from benchmark artifacts. The September 2026
run receipts are summarized in the project's long-running evaluation record.
Results from different corpus, retrieval and answer configurations are not
one-variable comparisons. Columns that matter for comparability:

- **Harness**: `truncated` = before fix F-17 our loader silently cut
  42.8% of conversation turns at 800 chars (numbers are valid for that
  harness and labelled, never deleted); `full` = the honest harness,
  benchmark delivered verbatim.
- **Write-time extraction**: the model that reads conversations and
  writes the fact tier. Rows are labelled `llama3.1-8B` (local) or
  `gpt-5.6-luna` (the 2026-08 write-time upgrade: 19,195 sessions
  re-extracted, 106,142 facts, supersession judged by gpt-4o-mini).
- **Memory backbone**: what the answer packet is primarily built from.
- **Answerer / Judge**: the judge is frozen (GPT-4o, the benchmark's
  official per-type prompts) in every row. We never tune the judge.

## Full runs and grading comparison through October 4, 2026

**Forward policy update:** GPT-4o-family inference is retired from new runs. Historical grades remain unchanged. The completed provisional Terra bridge regrades the same saved answers at 425/500, with 484/500 grade agreement and zero answer changes. This is not an architecture or answer-quality gain; [bridge evidence](results/terra-bridge-2026-10-04.json) preserves disagreements and assistant-review limits. See the [Luna foundation and evaluation migration](ENGLISH_LUNA_FOUNDATION_2026-10-04.md). Current multilingual studies have a separate [Sarvam research index](SARVAM_RESEARCH.md); their numbers are not English benchmark scores.

| Configuration | LongMemEval `_s` full 500 | Repeat status | Interpretation |
|---|---:|---|---|
| Precision-source pipeline, Luna answerer, official GPT-4o judge | **423/500 (84.6%)** | One run | Development-exposed; +5 correct versus each prior revised-pipeline repeat, but a separate configuration and no stability claim |
| Prior revised pipeline, same answerer and judge | **418/500 (83.6%)** | Two byte-identical repeats, both 418 | Repeated result for that exact configuration; 20 question-level grades differed between repeats |

The targeted 40-case, same-packet Luna/Terra model test improved 18→25 overall and 3→10 on 25 exact-evidence misses, with 15/15 stable controls in both arms. It is a development-selected diagnostic, not a 500-question score or a Terra default promotion. The completed broader Luna-standard versus Terra-balanced screen scores **84/150→92/150**, with13 gains/5 losses (net+8), below its preregistered+15 requirement. Current misses improve12/77→22/77 (net+10 versus required+12); stable controls decline54/54→52/54; all30 abstentions improve22→26. Integrity checks pass, but the candidate fails promotion gates. All18 changed grades received assistant source review; three apparent gains involve a likely judge false positive or source/category ambiguity. Official verdicts are preserved. The selected sample is not population accuracy. [Compact result and checks](../benchmarks/audits/english-combined-answer-2026-10-04/result.json), [architecture decision](ENGLISH_ARCHITECTURE_DECISION_2026-10-04.md). The verified full-set record remains 423/500 once and 418/500 twice. [PR #16](https://github.com/Sahith59/AgentMem-OS/pull/16) records the model-capacity evidence and its limit.

## Historical benchmark columns (not the current operating point)

| # | What | Harness | n | Backbone | Answerer | Score | Mean ctx tokens | Artifact |
|---|---|---|---|---|---|---|---|---|
| H1 | Historical Luna column, pooled 3 runs | full | 3×500 | verbatim+facts+profile | gpt-5.6-luna | **80.0% ± 0.5** (399/403/398) | 8,536 | `_500q_40k_fullturns_luna{,_r2,_r3}` |
| H2 | GPT-4o column, run 1 | full | 500 | verbatim+facts+profile | gpt-4o | 73.2% (366) | 8,561 | `_500q_40k_fullturns_r1` |
| H3 | Oracle diagnostic on a smaller selected set, not a ceiling | full | 150 | gold sessions only | gpt-5.6-luna | **89.3%** (134) | 4,557 | `_oracle150_luna_fullturns` |
| H4 | Historical full-context comparator; attribution/protocol parity requires review | — | 500 | entire haystack ~115k tokens | gpt-4o | 60.2% | ~115,000 | Historical project record |

**Write-time extraction upgrade (2026-08-17), single runs, not yet pooled:**

| # | What | n | Extraction | Answerer | Score | Mean ctx tokens | Artifact |
|---|---|---|---|---|---|---|---|
| W1 | Luna-extracted corpus, verbatim-primary packets | 500 | gpt-5.6-luna | gpt-5.6-luna | **82.6%** (413) | 8,524 | `_500q_lunacorpus_p1` |
| W2 | Same corpus, hybrid source routing (efficiency point) | 500 | gpt-5.6-luna | gpt-5.6-luna | 76.2% (381) | **4,401** | `_500q_lunacorpus_p3b_hybrid` |

W1 and W2 are **single runs**. Historical W1 does not establish an
extraction-only effect versus H1: the Luna corpus is untracked and exact
runtime parity was not independently established. The count increased from
399 in H1's first run to 413 in W1, but that cross-configuration difference
is descriptive, not causal.
W2 is the same memory at a different operating point: 48% fewer
context tokens for 6.4 points, with multi-session absorbing most of
the loss (93 to 77). Both are published because the accuracy-tokens
curve is the honest way to describe a memory system.

H1 versus H2 is also not a verified answerer-only comparison: saved context
token counts differ on 85 questions, so exact packet parity is unproven.
The answerer clearly matters in the later controlled 40-case test, but
its full-set contribution needs measurement. H3's 150-case oracle is not
an upper bound on future systems or the 500-question population.

## Retrieval recall, published beside accuracy (the pairing nobody shows)

The following historical retrieval study used 500 questions and the
retriever specified below (artifact `recall_at_k_results.json`). The later
precision run used a different retrieval configuration.

| Metric | @1 | @5 | @10 | @15 |
|---|---|---|---|---|
| ANY-gold session recall (the flavor vendors publish) | 77.0% | 93.8% | 98.4% | **99.0%** |
| ALL-gold session recall (what multi-hop questions require) | 24.2% | 80.8% | 91.2% | 95.4% |

In this historical configuration, ANY-gold Recall@15 was 99.0% while
QA accuracy was 80.0%. These measure different things. Even ALL-gold
session recall can miss the needed turn or a quantity inside it, so the
gap cannot be attributed to metric choice alone. A multi-hop question
that needs four sessions and retrieves only one still counts as an
ANY-gold recall success while its answer may be unsupported.

### Per-category, session-level (full tables)

ANY-gold = at least one gold session in the top k. ALL-gold = every
gold session in the top k (what a multi-hop answer actually requires).

| Category | ANY@5 | ALL@5 | ANY@10 | ALL@10 | ANY@15 | ALL@15 |
|---|---|---|---|---|---|---|
| single-session-user | 91.4% | 91.4% | 97.1% | 97.1% | 100.0% | 100.0% |
| single-session-assistant | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| single-session-preference | 73.3% | 73.3% | 96.7% | 96.7% | 96.7% | 96.7% |
| knowledge-update | 100.0% | 96.2% | 100.0% | 98.7% | 100.0% | 100.0% |
| temporal-reasoning | 91.7% | 71.4% | 97.0% | 87.2% | 97.0% | 91.7% |
| multi-session | 95.5% | 69.2% | 99.2% | 82.7% | 100.0% | 91.7% |
| **OVERALL** | **93.8%** | **80.8%** | **98.4%** | **91.2%** | **99.0%** | **95.4%** |

Read the multi-hop rows at k=5: ANY-gold says 95.5%, ALL-gold says
69.2%. That 26-point spread inside our own system is the honest size
of the trap in headline recall numbers.

### Methodology, precisely (so this is comparable or criticizable)

- **Retrieval unit**: the same production retriever ranks individual
  TURNS (multilingual-e5-small dense + TF-IDF, reciprocal-rank fusion
  k=60) over the question's full haystack.
- **Session-level recall (tables above)**: sessions are ranked by
  their best-ranked turn; Recall@k asks whether gold sessions appear
  among the top k SESSIONS.
- **Chunk-level recall (in progress, will be published beside this)**:
  the top k units are the TURNS themselves; recall counts gold
  sessions represented among the top-k turns. Stricter at small k
  (one verbose session can occupy several of the k slots).
- **Chunk-level results (artifact `recall_at_k_chunklevel_results.json`)**:
  ANY-gold @5/@10/@15 = 91.6% / 96.2% / 98.4%; ALL-gold = 69.0% /
  81.8% / 88.6%. Stricter than session-level exactly as theory
  predicts (a verbose session occupies several of the k slots), and
  published beside it so either unit can be compared.
- Vendor tables (e.g. Supermemory's "Recall@15 with aggregation") do
  not disclose their unit or their aggregation step; we publish both
  units so either comparison is possible, and label every table with
  its unit. We do not claim protocol identity with anyone.

## Main-line history (chronological)

| Era | Harness | n | Answerer | Score | Mean ctx tokens | What changed | Artifact |
|---|---|---|---|---|---|---|---|
| Jul 2026 | truncated | 150 | gpt-4o-mini | 63.3% (95) | n/r | first clean reproducible baseline | `_TRUE150` |
| Aug 2026 | truncated | 150 | gpt-4o | 72.0% (108) | n/r | answerer upgrade (+8.7, p=0.011) | `_TRUE150_4o` |
| Aug 2026 | truncated | 150 | gpt-4o | 73.3% (110) | n/r | fact-tier budget retune | `_cov35` |
| Aug 2026 | truncated | 3×150 | gpt-4o | 76.9% ± 1.0 (114/115/117) | 5,698 | dense retrieval | `_dense{,_repeat,_run3}` |
| Aug 2026 | truncated | 3×150 | gpt-4o | 79.3% ± 1.2 (120/120/117) | ~9,800 | context 24k→40k chars | `_ctx40k{,_r2,_r3}` |
| Aug 2026 | truncated | 500 | gpt-4o | 74.8% (374) | 8,600 | full question set (150-sample had overestimated; disclosed ±6.8 CI) | `_500q_40k_r1` |
| Aug 2026 | **full** | 500 | gpt-4o | 73.2% (366) | 8,561 | honest harness + F-19 packing (forensics in FAILURES.md) | `_500q_40k_fullturns_r1` |
| Aug 2026 | **full** | 3×500 | gpt-5.6-luna | **80.0% ± 0.5** | 8,536 | answerer column; gains concentrate in counting/temporal | `_500q_40k_fullturns_luna*` |

## Category smokes on the honest harness (validation runs, small n)

| Category | n | Answerer | Score | Context | Artifact |
|---|---|---|---|---|---|
| assistant-recall, pre-packing-fix | 56 | gpt-4o | 94.6% (53) | validates F-17 evidence restoration (was 78.6% truncated) | `_ssa56_fullturns` |
| assistant-recall, F-19 adaptive packing | 56 | gpt-4o | **96.4% (54)** | validates F-19 | `_ssa56_f19adaptive` |
| knowledge-update, flat snippets | 78 | gpt-4o | 80.8% (63) | the F-18 regression, kept on record | `_ku78_fullturns` |
| knowledge-update, tuned snippets | 78 | gpt-4o | 87.2% (68) | recovery to baseline | `_ku78_fullturns_snip800` |
| preference | 30 | gpt-4o | 53.3% (16) | judge-rubric-bound category (evidence coverage measured 0.87) | `_pref30_fullturns` |

## Probes that failed and stay published (truncated era, n=150 unless noted)

| Probe | Score | Verdict | Artifact |
|---|---|---|---|
| Structured answerer v1 (code computes answers) | 57.3% | refuted — computed path loses to free reasoning | `_structured` |
| Structured answerer v2 (code computes arithmetic only) | 65.3% | refuted | `_structured_v2` |
| Aggregation routing as default | 77.3% | failed pre-registered bar; ships opt-in | `_aggroute` |
| ctx0 span width | 75.3% | trade, not gain | `_ctx0` |
| Breadth-then-depth d=4 | 76.7% | trade, not gain | `_btd4` |
| Extracted-facts-primary memory (llama3.1-8B extraction) | 48.7% | 8B-extracted notes cannot carry the packet alone — the measured reason the backbone is verbatim, and the motivation for the frontier-extractor arc | `_gate_d_full150` |
| Facts-primary packets (gpt-5.6-luna extraction, 164q smoke) | 128/164 vs 140/164 verbatim | better notes close most but not all of the 2019 gap; 2.9k vs 8.5k tokens | `_smoke164_plate2_factsprimary` |
| F-22 cross-session activity ledgers (43 chronic counting failures) | 8/43 vs ~10 expected by chance | **refuted**: the answerer used the supplied count 4 times out of 20 and was mostly right to ignore it — question-blind ledgers cannot honor window constraints ("in March", "past two weeks") | `_f22_ledger43` |

## Reading rules

1. Never quote a single run where a pooled mean exists.
2. Never compare rows across different answerers, judges, splits, or
   harnesses without saying so.
3. Anything in this file can be reproduced from the repo; the eval
   command for every row is in the artifact's own config block.
