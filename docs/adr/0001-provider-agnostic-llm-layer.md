# ADR-0001: Provider-agnostic LLM layer

**Status:** Accepted · **Date:** 2026-11-07

## Context

The assistant needs an LLM for answer generation, query rewriting and evaluation
(LLM-as-judge). Constraints:

* Development must cost $0 and work offline (target laptop: RTX 3050 Ti, 4 GB VRAM, 16 GB RAM).
* Demos need faster/larger models than a 4 GB GPU can host.
* Free hosted tiers are rate-limited (HTTP 429), and any provider can have outages.
* An enterprise must be able to change vendor for cost, data-residency or quality reasons.

## Decision

Application code depends only on an `LLMClient` protocol. Concrete providers:

| Provider | Wire format | Cost | Default model |
|---|---|---|---|
| Ollama | OpenAI-compatible | free, local | `qwen2.5:3b` (~2 GB, fits 4 GB VRAM) |
| Groq | OpenAI-compatible | free tier | `qwen/qwen3.8-27b` |
| Gemini | OpenAI-compatible | free tier | `gemini-2.5-flash` |
| Anthropic | Messages API | paid | `claude-sonnet-5-5` |

Cross-cutting behaviour is composed as decorators around any client:
`Instrumented(Cached(Fallback([Retrying(p) for p in chain])))`.

We call the HTTP APIs with `httpx` directly instead of four vendor SDKs.

## Consequences

* Switching vendor is an `.env` change; no code change, no redeploy of logic.
* 429s are absorbed by backoff (honouring `Retry-After`) and failover, not surfaced to users.
* One error taxonomy (`retryable` vs not) across vendors.
* Tests mock the transport (`httpx.MockTransport`) — no keys or network in CI.
* Trade-off: vendor-specific features (tool use, prompt caching headers, streaming
  formats) must be added to each provider class explicitly. Accepted — we add them
  only when a phase needs them.

## Update 2026-11-07: Groq default model

Groq retired `llama-3.3-70b-versatile` (HTTP 404 `model_not_found`) — a reminder that hosted
model names are configuration, not code. The two strongest available models were compared
live on the full RAG pipeline (10 in-scope + 2 off-topic questions, sample corpus):

| Model | Correct | Grounded | Off-topic refused | Tokens | LLM calls | Typical latency |
|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | 10/10 | 10/10 | 2/2 | 18,991 | 15 (4 retries) | ~2 s |
| qwen/qwen3.8-27b | 10/10 | 10/10 | 2/2 | 13,033 | 11 (0 retries) | ~1 s |

Equal quality; Qwen is 31% cheaper and needs no retries → new default. The first run exposed
that gpt-oss writes citations as lenticular brackets (`【S1】`), which the verifier now
normalises (ADR-0006).

## Alternatives considered

* **LiteLLM** — broad provider coverage, but a large dependency whose abstraction
  we'd still wrap; our needs fit in ~200 lines we fully understand and test.
* **Vendor SDKs per provider** — four dependency trees, four error hierarchies.
* **Single hard-coded provider** — no free dev path, no resilience, vendor lock-in.
