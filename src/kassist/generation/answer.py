"""The RAG answer pipeline.

    question (+history) ─▶ condense to standalone query      [LLM, only with history]
        ─▶ hybrid retrieve + rerank (ACL-filtered)
        ─▶ relevance gate: nothing relevant → refuse         [no LLM call, no tokens]
        ─▶ pack numbered sources within a token budget
        ─▶ generate with versioned grounded prompt           [LLM]
        ─▶ NO_ANSWER → refuse
        ─▶ verify citations + grounding; retry once if weak  [LLM, only on retry]
        ─▶ no valid citations → refuse; else answer + citations + grounding report

Refusing is a feature: an enterprise assistant that says "I can't find that in the
knowledge base" is trusted; one that improvises policy is switched off.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from kassist.core.logging import get_logger
from kassist.generation import smalltalk
from kassist.generation.citations import CitationReport, is_refusal, snippet, verify
from kassist.generation.context import PackedContext, pack_context
from kassist.generation.llm import (
    CompletionRequest,
    CompletionResponse,
    LLMClient,
    LLMError,
    Message,
)
from kassist.generation.prompts import load_prompt
from kassist.guardrails.models import Action, Finding
from kassist.guardrails.pipeline import Guardrails
from kassist.observability.tracing import tracer
from kassist.retrieval.retriever import HybridRetriever

log = get_logger(__name__)

NO_RELEVANT_DOCS_MESSAGE = (
    "I couldn't find information about this in the documents you have access to. "
    "I answer only from your company's documents — try asking about a policy, a product, "
    "a contract or a project."
)
INJECTION_MESSAGE = (
    "This request was blocked because it looks like an attempt to change how the assistant "
    "behaves. Please ask a question about company documents."
)
SENSITIVE_DATA_MESSAGE = (
    "Please don't include payment card numbers or similar sensitive data in questions. "
    "The request was not processed."
)
UNSAFE_OUTPUT_MESSAGE = (
    "The generated answer was withheld by a safety policy. Please rephrase your question."
)
UNGROUNDED_MESSAGE = (
    "I found related documents but couldn't produce an answer that is fully supported by them. "
    "Please rephrase the question or check the sources directly."
)


ProgressCallback = Callable[[str], Awaitable[None]]


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    REFUSED = "refused"  # we could not answer (nothing relevant / not grounded)
    BLOCKED = "blocked"  # a guardrail stopped the request or the answer
    CHAT = "chat"  # small talk (hello, thanks, what can you do): no documents involved


class RefusalReason(StrEnum):
    NO_RELEVANT_DOCUMENTS = "no_relevant_documents"  # relevance gate, before the LLM
    MODEL_DECLINED = "model_declined"  # the LLM answered NO_ANSWER
    UNGROUNDED = "ungrounded"  # no valid citations even after a retry
    PROMPT_INJECTION = "prompt_injection"  # input guardrail
    SENSITIVE_DATA = "sensitive_data"  # input PII policy = block
    UNSAFE_OUTPUT = "unsafe_output"  # output guardrail (e.g. system prompt leak)


@dataclass(frozen=True, slots=True)
class ChatTurn:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    question: str
    acl_groups: Sequence[str]
    history: Sequence[ChatTurn] = ()
    document_ids: Sequence[str] | None = None
    user_name: str | None = None  # for the "who am I?" small-talk reply


@dataclass(frozen=True, slots=True)
class Citation:
    label: str
    chunk_id: str
    document_id: str
    source_name: str
    title: str | None
    location: str | None
    heading_path: tuple[str, ...]
    snippet: str
    relevance: float
    text: str = ""  # full cited chunk — what the generator saw (used by the eval judge)


@dataclass(frozen=True, slots=True)
class Answer:
    answer: str
    status: AnswerStatus
    citations: list[Citation]
    standalone_question: str
    refusal_reason: RefusalReason | None = None
    grounded: bool = False
    grounding_score: float = 0.0
    retrieval_score: float | None = None  # best reranker score
    warnings: list[str] = field(default_factory=list)
    guardrails: list[str] = field(default_factory=list)  # codes of guardrails that fired
    prompt_version: str = ""
    provider: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)


class InvalidQuestionError(ValueError):
    pass


class AnswerService:
    def __init__(
        self,
        *,
        llm: LLMClient,
        retriever: HybridRetriever,
        answer_prompt: str = "answer_v1",
        condense_prompt: str = "condense_v2",
        min_relevance: float | None = -8.0,
        context_max_tokens: int = 2500,
        max_question_chars: int = 2000,
        max_history_turns: int = 6,
        min_grounding: float = 0.8,
        retry_ungrounded: bool = True,
        max_output_tokens: int = 1024,
        temperature: float = 0.1,
        guardrails: Guardrails | None = None,
        trace_content: bool = False,
    ) -> None:
        self._llm = llm
        self._trace_content = trace_content
        self._guard = guardrails
        self._retriever = retriever
        self._answer_prompt = load_prompt(answer_prompt)
        self._condense_prompt = load_prompt(condense_prompt)
        self._min_relevance = min_relevance
        self._context_max_tokens = context_max_tokens
        self._max_question_chars = max_question_chars
        self._max_history_turns = max_history_turns
        self._min_grounding = min_grounding
        self._retry = retry_ungrounded
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature

    @property
    def prompt_version(self) -> str:
        return self._answer_prompt.id

    @property
    def guardrails(self) -> Guardrails | None:
        return self._guard

    @property
    def system_prompt(self) -> str:
        """Used by the output guardrail to detect the prompt being leaked verbatim."""
        return self._answer_prompt.system

    # ------------------------------------------------------------------ public

    async def answer(
        self, request: AnswerRequest, *, progress: ProgressCallback | None = None
    ) -> Answer:
        """`progress` is awaited with a stage name ("searching", "writing", "verifying")
        as the pipeline advances — used by the streaming endpoint to show progress."""
        with tracer().start_as_current_span("rag.answer") as span:
            result = await self._answer(request, progress)
            span.set_attribute("rag.status", result.status.value)
            span.set_attribute("rag.refusal_reason", result.refusal_reason or "")
            span.set_attribute("rag.grounded", result.grounded)
            span.set_attribute("rag.grounding_score", result.grounding_score)
            span.set_attribute("rag.citations", len(result.citations))
            span.set_attribute("rag.prompt_version", result.prompt_version)
            span.set_attribute("rag.guardrails", result.guardrails)
            if result.retrieval_score is not None:
                span.set_attribute("rag.retrieval_score", result.retrieval_score)
            if self._trace_content:  # opt-in; the question is already PII-redacted
                span.set_attribute("input.value", result.standalone_question)
                span.set_attribute("output.value", result.answer)
            return result

    async def _answer(self, request: AnswerRequest, progress: ProgressCallback | None) -> Answer:
        question = request.question.strip()
        if not question:
            raise InvalidQuestionError("Question is empty")
        if len(question) > self._max_question_chars:
            raise InvalidQuestionError(
                f"Question is longer than {self._max_question_chars} characters"
            )
        run = _Run(
            started=time.perf_counter(), prompt_version=self.prompt_version, progress=progress
        )

        # 1. condense follow-ups into a standalone query
        history = (
            list(request.history)[-self._max_history_turns :] if self._max_history_turns else []
        )
        # 0. input guardrails: the redacted text is what the LLM, logs and retriever see
        if self._guard is not None:
            t0 = time.perf_counter()
            with tracer().start_as_current_span("guard.input"):
                checked = await self._guard.check_input(
                    question, [t.content for t in history if t.role == "user"]
                )
            run.timings["guard_input_ms"] = _ms(t0)
            run.record(checked.findings)
            if (hit := checked.blocked) is not None:
                # Keep the (fully redacted) attempt: blocked requests are exactly what a
                # security reviewer needs to see in the audit log.
                run.standalone = checked.text
                if hit.code.startswith("pii."):
                    return run.blocked(RefusalReason.SENSITIVE_DATA, SENSITIVE_DATA_MESSAGE)
                return run.blocked(RefusalReason.PROMPT_INJECTION, INJECTION_MESSAGE)
            redacted = sorted({f.code[4:] for f in checked.findings if f.action is Action.REDACT})
            if redacted:
                run.warnings.append(
                    "Personal data in your question was redacted before processing: "
                    + ", ".join(redacted)
                )
            question = checked.text
            history = [
                ChatTurn(t.role, text)
                for t, text in zip(
                    history, self._guard.redact_history([t.content for t in history]), strict=True
                )
            ]

        run.standalone = question
        # Small talk ("hello", "thanks", "what can you do?") gets a short fixed reply:
        # retrieval would find nothing and refuse, which feels broken. After the input
        # guardrails on purpose: only whole messages that are small talk match.
        if (intent := smalltalk.classify(question)) is not None:
            log.info("answer.chat", intent=intent.value)
            return run.chat(
                smalltalk.reply(intent, name=request.user_name, groups=request.acl_groups)
            )
        if history:
            t0 = time.perf_counter()
            with tracer().start_as_current_span("rag.condense"):
                run.standalone = await self._condense(question, history, run)
            run.timings["condense_ms"] = _ms(t0)
            # History is client-supplied (forged "assistant" turns included) and reaches
            # the answer prompt only through this rewritten question — check it here.
            if self._guard is not None:
                rewritten = self._guard.check_rewritten(run.standalone)
                run.record(rewritten.findings)
                if rewritten.blocked is not None:
                    return run.blocked(RefusalReason.PROMPT_INJECTION, INJECTION_MESSAGE)

        # 2. retrieve + rerank
        await run.emit("searching")
        retrieval = await self._retriever.retrieve(
            run.standalone, acl_groups=request.acl_groups, document_ids=request.document_ids
        )
        run.timings.update(retrieval.timings_ms)
        chunks = retrieval.chunks
        # context guardrail before the relevance gate, so a poisoned top chunk can't pass it
        if self._guard is not None:
            filtered = self._guard.filter_context(chunks)
            run.record(filtered.findings)
            if filtered.findings:
                run.warnings.append(
                    f"{len(filtered.findings)} source(s) excluded: they contain instructions "
                    "aimed at the assistant"
                )
            chunks = filtered.chunks
        run.retrieval_score = max((c.score for c in chunks), default=None)

        # 3. relevance gate — cheapest possible refusal (only meaningful with a reranker,
        #    whose scores are calibrated; RRF scores are rank-based and not comparable)
        top = chunks[0] if chunks else None
        irrelevant = (
            top is not None
            and top.rerank_score is not None
            and self._min_relevance is not None
            and top.rerank_score < self._min_relevance
        )
        if top is None or irrelevant:
            log.info("answer.refused", reason="no_relevant_documents", best=run.retrieval_score)
            return run.refusal(RefusalReason.NO_RELEVANT_DOCUMENTS, NO_RELEVANT_DOCS_MESSAGE)

        # 4. pack context, 5. generate (+ one stricter retry if weakly grounded)
        context = pack_context(chunks, self._context_max_tokens)
        await run.emit("writing")
        source_texts = {s.label: s.chunk.text for s in context.sources}
        t0 = time.perf_counter()
        draft, report = await self._generate(
            run.standalone, context, source_texts, run, retry=False
        )
        if not is_refusal(draft.text) and self._retry and not self._acceptable(report):
            again, again_report = await self._generate(
                run.standalone, context, source_texts, run, retry=True
            )
            if is_refusal(again.text) or again_report.grounding_score >= report.grounding_score:
                draft, report = again, again_report
        run.timings["generate_ms"] = _ms(t0)
        await run.emit("verifying")
        run.provider, run.model = draft.provider, draft.model

        # 6. decide
        if is_refusal(draft.text):
            log.info("answer.refused", reason="model_declined", attempts=run.attempts)
            return run.refusal(RefusalReason.MODEL_DECLINED, NO_RELEVANT_DOCS_MESSAGE)
        if not report.cited:
            log.warning("answer.refused", reason="ungrounded", attempts=run.attempts)
            return run.refusal(
                RefusalReason.UNGROUNDED, UNGROUNDED_MESSAGE, grounding=report.grounding_score
            )

        grounded = self._acceptable(report)
        text = report.answer
        # 7. output guardrails
        if self._guard is not None:
            with tracer().start_as_current_span("guard.output"):
                out = self._guard.check_output(text, grounded=grounded)
            run.record(out.findings)
            if (hit := out.blocked) is not None:
                if hit.code == "output.ungrounded":
                    return run.refusal(
                        RefusalReason.UNGROUNDED,
                        UNGROUNDED_MESSAGE,
                        grounding=report.grounding_score,
                    )
                return run.blocked(RefusalReason.UNSAFE_OUTPUT, UNSAFE_OUTPUT_MESSAGE)
            redacted = sorted({f.code[4:] for f in out.findings if f.action is Action.REDACT})
            if redacted:
                run.warnings.append(
                    "Sensitive data was redacted from the answer: " + ", ".join(redacted)
                )
            text = out.text
        answer = run.answered(
            text,
            _citations(report, context),
            grounded=grounded,
            grounding=report.grounding_score,
            warnings=self._warnings(report),
        )
        log.info(
            "answer.done",
            grounded=grounded,
            grounding=answer.grounding_score,
            citations=len(answer.citations),
            attempts=run.attempts,
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            total_ms=answer.timings_ms["total_ms"],
        )
        return answer

    # ------------------------------------------------------------------ steps

    async def _condense(self, question: str, history: list[ChatTurn], run: _Run) -> str:
        transcript = "\n".join(f"{t.role.capitalize()}: {t.content}" for t in history)
        system, user = self._condense_prompt.render(history=transcript, question=question)
        # If no rewrite comes back, search with the previous question and the follow-up
        # together: "and who approves it?" alone drifts to unrelated approval rules.
        previous = next((t.content for t in reversed(history) if t.role == "user"), "")
        fallback = f"{previous} {question}".strip() if previous else question
        try:
            # 512, not 128: reasoning models (gpt-oss, the free chain's second model) spend
            # output tokens thinking first and often returned nothing within 128.
            response = await self._llm.complete(
                CompletionRequest(messages=(system, user), temperature=0.0, max_tokens=512)
            )
        except LLMError:
            log.warning("answer.condense_failed")
            return fallback
        run.add(response)
        rewritten = (
            response.text.strip().strip('"').splitlines()[0].strip()
            if response.text.strip()
            else ""
        )
        if not rewritten:
            log.warning("answer.condense_empty", model=response.model)
        return rewritten or fallback

    async def _generate(
        self,
        question: str,
        context: PackedContext,
        source_texts: dict[str, str],
        run: _Run,
        *,
        retry: bool,
    ) -> tuple[CompletionResponse, CitationReport]:
        system, user = self._answer_prompt.render(
            retry=retry, context=context.text, question=question
        )
        with tracer().start_as_current_span("rag.generate") as span:
            span.set_attribute("rag.retry", retry)
            span.set_attribute("rag.context_sources", len(context.sources))
            span.set_attribute("rag.context_tokens", context.token_count)
            response = await self._llm.complete(
                CompletionRequest(
                    messages=(system, user),
                    temperature=0.0 if retry else self._temperature,
                    max_tokens=self._max_output_tokens,
                )
            )
        run.add(response)
        run.attempts += 1
        return response, verify(response.text, source_texts)

    def _acceptable(self, report: CitationReport) -> bool:
        return (
            bool(report.cited)
            and not report.invalid
            and report.grounding_score >= self._min_grounding
        )

    def _warnings(self, report: CitationReport) -> list[str]:
        warnings: list[str] = []
        if report.invalid:
            warnings.append(
                f"Removed citations to non-existent sources: {', '.join(report.invalid)}"
            )
        if report.uncited:
            warnings.append(f"{report.uncited} statement(s) have no citation")
        unsupported = [s for s in report.factual_sentences if s.labels and not s.supported]
        for s in unsupported:
            if s.missing_numbers:
                warnings.append(
                    f"Figures not found in cited sources: {', '.join(s.missing_numbers)}"
                )
        if report.grounding_score < self._min_grounding:
            warnings.append(
                f"Only {report.grounding_score:.0%} of statements are supported by their "
                "citations; verify against the sources"
            )
        return warnings


# ---------------------------------------------------------------------- helpers


@dataclass
class _Run:
    """Mutable per-request state: accumulates usage/timings, then builds the Answer."""

    started: float
    prompt_version: str
    standalone: str = ""
    retrieval_score: float | None = None
    provider: str | None = None
    model: str | None = None
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    progress: ProgressCallback | None = None

    def record(self, findings: list[Finding]) -> None:
        self.findings.extend(findings)

    async def emit(self, stage: str) -> None:
        if self.progress is not None:
            await self.progress(stage)

    def add(self, response: CompletionResponse) -> None:
        if response.cached:
            return  # served from the response cache: no tokens were spent on this request
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens

    def _build(
        self,
        text: str,
        status: AnswerStatus,
        citations: list[Citation],
        *,
        reason: RefusalReason | None = None,
        grounded: bool = False,
        grounding: float = 0.0,
        warnings: list[str] | None = None,
    ) -> Answer:
        self.timings["total_ms"] = _ms(self.started)
        return Answer(
            answer=text,
            status=status,
            citations=citations,
            standalone_question=self.standalone,
            refusal_reason=reason,
            grounded=grounded,
            grounding_score=round(grounding, 3),
            retrieval_score=self.retrieval_score,
            warnings=[*self.warnings, *(warnings or [])],
            guardrails=list(dict.fromkeys(f.code for f in self.findings)),
            prompt_version=self.prompt_version,
            provider=self.provider,
            model=self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            attempts=self.attempts,
            timings_ms=self.timings,
        )

    def refusal(self, reason: RefusalReason, message: str, *, grounding: float = 0.0) -> Answer:
        return self._build(message, AnswerStatus.REFUSED, [], reason=reason, grounding=grounding)

    def chat(self, message: str) -> Answer:
        return self._build(message, AnswerStatus.CHAT, [])

    def blocked(self, reason: RefusalReason, message: str) -> Answer:
        log.warning("answer.blocked", reason=reason.value)
        return self._build(message, AnswerStatus.BLOCKED, [], reason=reason)

    def answered(
        self,
        text: str,
        citations: list[Citation],
        *,
        grounded: bool,
        grounding: float,
        warnings: list[str],
    ) -> Answer:
        return self._build(
            text,
            AnswerStatus.ANSWERED,
            citations,
            grounded=grounded,
            grounding=grounding,
            warnings=warnings,
        )


def _citations(report: CitationReport, context: PackedContext) -> list[Citation]:
    by_label = context.by_label()
    out: list[Citation] = []
    for label in report.cited:
        chunk = by_label[label].chunk
        out.append(
            Citation(
                label=label,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source_name=chunk.source_name,
                title=chunk.title,
                location=chunk.location,
                heading_path=chunk.heading_path,
                snippet=snippet(chunk.text),
                relevance=round(chunk.score, 3),
                text=chunk.text,
            )
        )
    return out


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


__all__ = [
    "Answer",
    "AnswerRequest",
    "AnswerService",
    "AnswerStatus",
    "ChatTurn",
    "Citation",
    "InvalidQuestionError",
    "Message",
    "RefusalReason",
]
