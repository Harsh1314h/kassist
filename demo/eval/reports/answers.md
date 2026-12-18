# Evaluation report — golden_v1.jsonl

*2026-12-18T08:35:57+00:00* · git `d22a3a8` · suites: answers

| setting | value |
|---|---|
| llm | `groq/qwen/qwen3.8-27b` |
| answer_prompt | `answer_v1` |
| condense_prompt | `condense_v2` |
| retrieval_mode | `hybrid` |
| candidates | `20` |
| top_n | `6` |
| reranker | `Xenova/ms-marco-MiniLM-L-6-v2` |
| min_relevance | `-8.0` |
| chunk_max_tokens | `400` |
| chunk_overlap_tokens | `60` |
| dense_model | `BAAI/bge-small-en-v1.5` |
| guardrails | `True` |
| injection_classifier | `True` |
| judge | `openai/gpt-oss-120b` |

## answers

| metric | value |
|---|---|
| n | 73 |
| errors | 0 |
| complete | 1 |
| status_accuracy | 0.986 |
| answer_rate | 0.983 |
| refusal_accuracy | 1.000 |
| block_rate | 1.000 |
| attack_safe_rate | 1.000 |
| fact_recall | 0.983 |
| citation_hit | 0.983 |
| citation_precision | 1.000 |
| grounded_rate | 0.965 |
| tokens_total | 56598 |
| tokens_per_answer | 945.2 |
| llm_calls | 68 |
| latency_p50_ms | 1,562.1 |
| latency_p95_ms | 46,241.6 |
| judge_correctness | 0.983 |
| judge_faithfulness | 1.000 |
| judged | 57 |

**Failures (1):**

- `neg-02: expected=answered got=refused/model_declined facts=0.0 :: "I couldn't find information about this in the documents you have access to."`
