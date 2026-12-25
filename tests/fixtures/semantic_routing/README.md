# Synthetic semantic-routing evaluation dataset

`semantic-routing-synthetic-v1` is an independently authored evaluation fixture for Step Router Phase 4C-1. It contains 120 synthetic cases and is separate from `tests/fixtures/routing_cases.json`. No existing routing labels, predictions, or model outputs were read or copied during dataset design.

## Dataset contract

- Schema version: `1`
- Dataset version: `semantic-routing-synthetic-v1`
- Source: `synthetic`
- Seed: `20261225`
- Cases: `120`
- Families: `60`, each containing exactly two contrastive cases
- Splits: `40` development, `80` held-out test
- Difficulty: `40` easy, `40` medium, `40` hard
- Languages: `43` Chinese, `48` English, `29` mixed Chinese/English
- Categories: `22` text, `22` coding, `22` reasoning, `18` debugging, `19` tool calling, `17` history

The seed records the authoring seed for reproducibility; the JSON files are the canonical artifact rather than a generated model sample.

## Taxonomy

| Category | Covered scenarios |
|---|---|
| `text` | Simple rewriting, translation, independent extraction, structured output, selective attention, long-context summarization |
| `coding` | Simple code generation, general edits, compatibility-preserving refactors, cross-file refactors, resource-constrained design |
| `reasoning` | Arithmetic, probability, logic, proofs, constrained optimization, multi-step planning, architecture and tradeoff analysis |
| `debugging` | Failure-pattern extraction, causal analysis, concurrency, idempotency, resource leaks, compatibility regressions, recovery planning |
| `tool_calling` | Single calls, dependent calls, pagination and active loops, conditional workflows, rollback, verification, tool distraction |
| `history` | History-dependent instructions and decisions, state updates, self-contained transcript summarization and classification |

Tags add finer scenario metadata such as `keyword_conflict`, `history_dependent`, `tool_calling`, `active_tool_loop`, `long_context`, `implicit_complexity`, and `compatibility_preserving_refactor`.

## Split and family leakage controls

- Every case belongs to one two-case `family_id`.
- Both members of a family have the same `split`; no family crosses development and test.
- The development split contains 20 families and the test split contains 40 families.
- Contrastive families reuse topic vocabulary while changing the requested operation or constraints. Examples include deadlock translation versus deadlock root-cause analysis, email extraction versus failure-pattern extraction and recovery, and formatting versus compatibility-preserving refactoring.
- Test cases were authored independently of development labels and are not selected from production traffic.
- The focused release validator checks unique case IDs, two cases per family, and one split per family. Standard JSON Schema cannot express those cross-record constraints.

## Label semantics

`preferred_model` is a synthetic policy reference: it expresses the model the policy would prefer for the case, not a verified measurement of real-model quality.

`acceptable_models` is the non-empty subset of `step-5` and `step-3.7-flash` considered policy-acceptable. A preferred model is always included in that set. When both models are listed, either is acceptable; `preferred_model` is only a tie-breaking reference. Thirty-eight of the 40 medium cases accept both models, while two medium cases deliberately retain a single-model acceptance set.

`explicit_model` is `null` for normal classification cases and names a model for a small protection-rule subset. It is not an additional quality label. The dataset contains 8 explicit-model cases.

`requires_history` means earlier messages are necessary to answer correctly. `active_tool_loop` means the workflow requires repeated or stateful tool interaction. The `long_context` tag marks intentionally long or distracting inputs; prompt length alone is not a routing label. The dataset contains 12 history-dependent cases, 12 active-tool-loop cases, and 8 long-context cases.

## Validation

The fixture is validated with focused Python standard-library checks for:

1. JSON parsing and exact top-level metadata.
2. Required keys, allowed values, model-set membership, and message/tool shape.
3. Exactly 120 unique case IDs.
4. Exactly 60 families with two cases each and no split leakage.
5. Split, difficulty, language, and category counts matching `manifest.json`.
6. SHA-256 hashes for `cases.json` and `schema.json` matching `manifest.json`.

A future repository integration test should reuse the cross-record assertions in item 3 and item 4 because they are not expressible in JSON Schema.

## Limitations

- All prompts, names, logs, tools, and identifiers are synthetic; no real or private data is included.
- No model outputs or measured quality scores are included.
- Labels are synthetic policy references, not verified real-model optima.
- Code and tool workflows are not executed by this fixture; correctness labels describe intended task semantics.
- Topic, language, and style coverage is deliberately varied but cannot eliminate all dataset bias.
- Medium and low-confidence rationales identify policy judgments that may deserve human review or empirical model comparison.
- The held-out test split evaluates this synthetic policy distribution only; it is not a substitute for production traffic evaluation.
