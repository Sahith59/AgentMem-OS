# AgentMem OS project guide

AgentMem OS gives an agent a history outside its current prompt. Two questions guide this research. Can the reader find the right original evidence when a conversation spans many sessions? Can it tell a request from an actual change?

## Start with one example

Suppose someone asks to move a Friday delivery to Saturday if a slot opens. The update fails. Their preference is Saturday under a condition, the confirmed date is still Friday and the action failed. Answering those questions needs three different records. A similar problem occurs in English counting questions. A second mention can describe the same visit, while a second visit to the same venue can be a separate event.

## Follow the code

| Step | Start here | What to check |
| --- | --- | --- |
| Receive a turn | [HTTP](../api/app.py), [CLI](../cli/main.py), [MCP](../mcp_server/server.py) | Session, agent and speaker identity. Each entry point has its own wiring. |
| Persist | [ConversationStore](../storage/store.py), [models](../db/models.py), [cache](../cache/redis_client.py) | The database records the turn. Cache, graph and background work can have different completion times. |
| Derive memory | [Consolidation V2](../llm/consolidation_v2.py), [facts](../db/semantic_facts.py), [supersession](../llm/supersession.py), [profiles](../llm/profile_extractor.py) | Track the original user evidence, occurrence date, correction and status. Keep an unknown event date unknown. |
| Link related information | [Graph](../db/knowledge_graph.py), [aliases](../db/entity_aliases.py), [fact links](../db/fact_entities.py) | Check owner, language, scope and whether two similar names actually refer to the same entity. |
| Retrieve and pack | [Assembler](../llm/context_assembler.py), [retrieval](../llm/multi_vector_retrieval.py), [selection](../llm/source_aware_selection.py), [packing](../llm/ranked_chunk_packing.py) | Check what the final reader saw, including dates, pronouns and conditions. Several packing policies are opt-in. |
| Share across agents | [Namespaces](../agents/namespace_manager.py), [federation](../agents/memory_federation.py), [trust](../agents/trust_network.py) | Distinguish a branch of a conversation from inheritance between agent namespaces. Check sharing permissions separately from trust scores. |
| Measure answers | [English harness](../benchmarks/qa_accuracy_eval.py), [evaluator](../benchmarks/evaluator_v1/contract.py), [model policy](../benchmarks/model_policy.py) | Record the reader, grader, context budget, corpus, repeated attempts and answer parser. Historical scripts can contain retired defaults. |
| Measure actions | [Native controls](../benchmarks/sarvam_native_controls/), [evidence views](../benchmarks/sarvam_evidence_views.py), [receipts](../benchmarks/sarvam_receipt_reporting.py) | Inspect the requested change, executed operation, resulting state, clarification and what the model reported. |

### Important differences between application and research

- Explicit V2 consolidation retains original turns as it derives facts. The automatic [legacy consolidation path](../llm/consolidation_engine.py) can remove turns after summarization. Test retention and recovery on disposable storage before using valuable histories.
- The last full English experiment used a frozen partial fact migration, lexical search and extra original turns. Profile, global and procedural tiers were disabled. Changing the application defaults does not recreate that run.
- A source receipt establishes where text came from. It cannot tell whether the text is true, up to date or sufficient. Inspect the final answer, including losses on previously correct questions.
- The latest Sarvam experiment replayed reports on existing histories. It made no new backend changes. Comparing reporter output with the actual operation is essential.

## Research checkpoints

| Period | Evidence | Consequence |
| --- | --- | --- |
| Spring and summer 2026 | [Earlier benchmarks](BENCHMARKS.md), [failure history](FAILURES.md), [decisions](DECISIONS.md) | Early simulation scores, truncated contexts and full-turn QA represent different experiments. |
| September and October | [English results](RESULTS.md), [grading bridge](results/TERRA_BRIDGE_2026-10-04.md) | The last full score was 423/500 once. Regrading the same answers yielded 425. A new method needs a matched control. |
| October and November | [Multilingual studies](SARVAM_RESEARCH.md), [roadmap](INDIC_ROADMAP.md) | Several reporting fixes had mixed effects. The next comparator must preserve requests, conditions and verified state for the right booking. |
| November and December | [Event identity, source review and counting](results/ENGLISH_RESEARCH_2026-12-05.md) | The new writer and selector stopped. Test simple enumeration on fresh histories before deciding whether a learned method is warranted. |

## Check the published numbers locally

From the repository root, run the following with Python 3.11 or newer. This command needs only the standard library and does not start the application or call a provider.

```sh
python3 tests/test_research_snapshots.py
```

The checks use the published [English](results/english-2026-12-05.json) and [Sarvam](results/sarvam-2026-11-25.json) counts. They check paired changes and denominators and recompute calendar macro-F1. The aggregate files omit original conversations, prompts, model outputs and account details. They support checking arithmetic. Full replay of those hosted runs requires the corresponding original inputs and receipts.

For the public component experiments, see [English event writer](../benchmarks/english_event_writer/README.md) and [calendar operations](../benchmarks/english_calendar_operation/README.md). The [October Sarvam archive](../benchmarks/audits/sarvam-source-interpretation-2026-10-13/README.md) has a separate offline replay protocol.

## Before developing

Check [configuration](../config.yaml) and storage paths first. Importing the [database engine](../db/engine.py) can initialize tables. Use a disposable data directory, an isolated database and separate cache settings. Keep secrets outside version control.

Read the [CI test selection](../.github/workflows/ci.yml) and [test isolation fixture](../tests/conftest.py). Run explicit test files in separate processes. **Avoid unrestricted pytest collection.** The legacy `tests/test_e2e_claude.py` can send paid model requests during collection. The research checks above avoid that path entirely.
