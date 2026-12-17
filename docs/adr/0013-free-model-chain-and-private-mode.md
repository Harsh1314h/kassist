# ADR-0013: A free model chain that degrades instead of failing, and a private mode

**Status:** Accepted · **Date:** 2026-12-17

## Context

The deployment must cost nothing to run. The best free hosted inference available is
Groq's free tier: fast, but capped per model per day (about 1,000 requests or 200k
tokens for the larger models), with no service-level agreement. Two failure modes made
the existing setup unsuitable for daily use: when the daily quota ran out, Groq answered
429 with a `Retry-After` of hours, and the retry layer slept (up to its cap) and retried
before giving up — every question waited a minute and then failed. And a company may
have documents that must not be sent to any third party at all.

Alternatives considered for free hosted inference: Google Gemini's free tier was rejected
for company documents because its terms let Google use free-tier prompts to improve its
products and have them read by human reviewers; OpenRouter's free models route to
providers with differing retention; other free tiers offered no advantage over Groq.

## Decision

**A chain of models, not of providers.** `LLM_FALLBACK_PROVIDERS` entries may name a
model: `groq:openai/gpt-oss-120b`. Free-tier quotas are per model, so the production
default — `qwen/qwen3.8-27b`, then `openai/gpt-oss-120b`, then the local Ollama model —
roughly doubles the free hosted capacity before falling back to the local model, which
has no quota.

**Fail over now, come back later.** A rate limit whose `Retry-After` exceeds the retry cap
is raised immediately (`llm.quota_exhausted` is logged). The fallback chain then skips a
failed provider for as long as its `Retry-After` says (bounded to an hour), or a short
cooldown for other errors, so later questions do not first wait on a provider known to be
down. If every provider is cooling down, all are tried anyway.

**Private mode.** `LLM_PRIVATE_MODE=true` restricts the chain to the local model and turns
off everything else that would send question-derived data out: the hosted Prompt Guard
classifier (pattern-based detection still runs) and Langfuse export. Hosted keys are not
required in this mode.

**Local model.** `qwen2.5:3b` on Ollama, kept loaded (`OLLAMA_KEEP_ALIVE=-1`).

## Verification (2026-12-17)

* Live: both Groq models answered; with the first model deliberately misconfigured, the
  chain answered from the second. Prompt Guard scored a benign question 0.0003 and a
  jailbreak 0.91.
* Private mode inside the production stack (x86 laptop CPU, Docker): correct, cited
  answers from `qwen2.5:3b` in 19–46 s; off-topic questions still refused in under a
  second (relevance gate, no model call). A 0.5B model was too weak (declined to answer).

## Consequences

* Answers never stop because a free quota ran out; they become slower.
* Private mode is a real option for confidential collections, at CPU speed.
* Paid inference stays a configuration change (`LLM_PROVIDER=anthropic`, ADR-0001).
