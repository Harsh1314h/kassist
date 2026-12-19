"""Typed, validated application settings.

Every tunable lives here and is read from environment variables (or `.env`).
Secrets are `SecretStr`, so they never show up in logs, reprs or tracebacks.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Environment(StrEnum):
    DEV = "dev"
    TEST = "test"
    PROD = "prod"


class LLMProviderName(StrEnum):
    OLLAMA = "ollama"
    GROQ = "groq"
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"


class ProviderConfig(BaseModel):
    """Resolved connection details for a single LLM provider."""

    name: LLMProviderName
    base_url: str
    model: str
    api_key: SecretStr | None = None


_COMMON = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


LLMTarget = tuple[LLMProviderName, str | None]  # provider, model (None = provider default)


def parse_target(entry: str) -> LLMTarget:
    """'groq' -> (GROQ, None); 'groq:openai/gpt-oss-120b' -> (GROQ, 'openai/gpt-oss-120b')."""
    name, _, model = entry.strip().partition(":")
    try:
        provider = LLMProviderName(name.strip().lower())
    except ValueError:
        options = ", ".join(p.value for p in LLMProviderName)
        raise ValueError(f"Unknown LLM provider '{name}' (expected one of: {options})") from None
    return provider, (model.strip() or None)


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="LLM_")

    provider: LLMProviderName = LLMProviderName.OLLAMA
    # Tried in order when the one before fails or is out of quota. Each entry is a
    # provider, optionally with a model: "groq:openai/gpt-oss-120b,ollama". Two models
    # on the same free provider have separate quotas, so this multiplies free capacity.
    fallback_providers: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Private mode: answers come only from the local model (Ollama) and nothing about a
    # question leaves the server: no hosted LLM, no hosted injection classifier, no
    # hosted tracing. For confidential documents; slower on CPU-only servers.
    private_mode: bool = False
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, gt=0)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)
    # Client-side pacing per provider/model; 0 = off. Set just under the provider's
    # tokens-per-minute limit (Groq free tier is 8000 -> use ~7000).
    tokens_per_minute: int = Field(default=0, ge=0)
    # With a fallback chain: a model whose budget is full for longer than this hands the
    # request to the next model instead of making the user wait. 0 = always wait.
    pacing_max_wait_s: float = Field(default=5.0, ge=0)
    cache_enabled: bool = True
    cache_max_entries: int = Field(default=1024, gt=0)
    cache_ttl_s: float = Field(default=3600.0, gt=0)

    @field_validator("fallback_providers", mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("fallback_providers")
    @classmethod
    def _valid_targets(cls, value: list[str]) -> list[str]:
        for entry in value:
            parse_target(entry)
        return value

    def targets(self) -> list[LLMTarget]:
        """The chain to try, in order. Private mode keeps only the local model."""
        chain: list[LLMTarget] = [(self.provider, None)]
        chain += [parse_target(entry) for entry in self.fallback_providers]
        if self.private_mode:
            chain = [t for t in chain if t[0] is LLMProviderName.OLLAMA] or [
                (LLMProviderName.OLLAMA, None)
            ]
        return chain

    @model_validator(mode="after")
    def _no_duplicates(self) -> LLMSettings:
        chain = [(self.provider, None), *(parse_target(e) for e in self.fallback_providers)]
        if len(set(chain)) != len(chain):
            raise ValueError(
                "LLM_FALLBACK_PROVIDERS repeats a provider/model already in the chain "
                "(the primary LLM_PROVIDER counts as its default model)"
            )
        return self


class ProviderSettings(BaseSettings):
    """Per-provider endpoints, models and keys. Field names map 1:1 to env vars."""

    model_config = _COMMON

    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:3b"

    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "qwen/qwen3.8-27b"  # see ADR-0001 for the live comparison
    groq_api_key: SecretStr | None = None

    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    gemini_model: str = "gemini-2.5-flash"
    gemini_api_key: SecretStr | None = None

    anthropic_base_url: str = "https://api.anthropic.com/v1"
    anthropic_model: str = "claude-sonnet-5-5"
    anthropic_api_key: SecretStr | None = None

    @field_validator("groq_api_key", "gemini_api_key", "anthropic_api_key", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    def resolve(self, name: LLMProviderName, model: str | None = None) -> ProviderConfig:
        prefix = name.value
        api_key: SecretStr | None = getattr(self, f"{prefix}_api_key", None)
        if name is not LLMProviderName.OLLAMA and api_key is None:
            raise ValueError(
                f"Provider '{prefix}' is selected but {prefix.upper()}_API_KEY is not set"
            )
        return ProviderConfig(
            name=name,
            base_url=getattr(self, f"{prefix}_base_url"),
            model=model or getattr(self, f"{prefix}_model"),
            api_key=api_key,
        )


class IngestionSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="INGEST_")

    chunk_max_tokens: int = Field(default=400, ge=64, le=2048)
    chunk_overlap_tokens: int = Field(default=60, ge=0)
    max_upload_mb: float = Field(default=25.0, gt=0)
    # The upload size alone does not bound the work a file causes (zip bombs, huge page
    # or row counts, hours of embedding). See kassist/ingestion/limits.py and ADR-0011.
    max_uncompressed_mb: float = Field(default=100.0, gt=0)  # DOCX/XLSX once unpacked
    max_pdf_pages: int = Field(default=2000, gt=0)
    max_table_rows: int = Field(default=100_000, gt=0)  # CSV rows / XLSX rows over all sheets
    max_chunks: int = Field(default=5000, gt=0)  # chunks embedded for one document
    # Durable queue (ADR-0012): originals are kept here so queued work survives restarts.
    upload_dir: Path = Path("var/uploads")
    # Each file is parsed in a child process killed after this long; 0 = parse in a
    # thread with no time limit (only for trusted input).
    parse_timeout_s: float = Field(default=120.0, ge=0)
    parse_max_memory_mb: int = Field(default=2048, ge=0)  # Linux only; 0 = unlimited
    worker_in_api: bool = True  # False when a separate `kassist worker` runs (Compose)
    worker_poll_s: float = Field(default=2.0, gt=0)
    worker_lease_s: float = Field(default=600.0, gt=0)  # PROCESSING longer = worker died
    worker_max_attempts: int = Field(default=3, ge=1)
    worker_metrics_port: int = Field(default=0, ge=0, le=65535)  # 0 = no metrics endpoint
    default_acl_groups: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["public"])

    @field_validator("default_acl_groups", mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> IngestionSettings:
        if self.chunk_overlap_tokens >= self.chunk_max_tokens // 2:
            raise ValueError(
                "INGEST_CHUNK_OVERLAP_TOKENS must be < half of INGEST_CHUNK_MAX_TOKENS"
            )
        return self


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="EMBED_")

    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    batch_size: int = Field(default=32, gt=0)
    cache_dir: str = "models"


class RetrievalSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="RETRIEVAL_")

    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    candidates: int = Field(default=20, ge=1, le=200)  # per arm (dense, sparse) before fusion
    top_n: int = Field(default=6, ge=1, le=50)  # chunks kept after reranking
    rerank_enabled: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_batch_size: int = Field(default=1, ge=1)  # 1 is fastest on CPU (no padding)
    # Below this reranker score (a logit) the best chunk is judged irrelevant and the
    # assistant refuses without calling the LLM. Recalibrated in Phase 4 on 55 answerable +
    # 7 off-topic questions: -8.0 gives 0 false refusals (lowest answerable: -7.3) and still
    # refuses 57% of off-topic questions for free. False refusals cost trust; a missed
    # off-topic question only costs one LLM call, which then answers NO_ANSWER (ADR-0008).
    min_relevance: float = -8.0
    context_max_tokens: int = Field(default=2500, ge=200)


class GenerationSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="GEN_")

    answer_prompt: str = "answer_v1"  # file in kassist/generation/prompts/
    condense_prompt: str = "condense_v2"
    max_question_chars: int = Field(default=2000, ge=10)
    max_history_turns: int = Field(default=6, ge=0)
    # Share of factual sentences that must be supported by the source they cite.
    min_grounding: float = Field(default=0.8, ge=0.0, le=1.0)
    retry_ungrounded: bool = True


class GuardrailSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="GUARD_")

    enabled: bool = True
    policy_file: str | None = None  # None = packaged kassist/guardrails/policy.toml
    # Llama Prompt Guard 2 via Groq: ~130 ms, 0 tokens. Used only when a Groq key is set;
    # pattern-based detection always runs.
    classifier_enabled: bool = True
    classifier_model: str = "meta-llama/llama-prompt-guard-2-86m"

    @field_validator("policy_file", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value


class ObservabilitySettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="OBS_")

    metrics_enabled: bool = True  # Prometheus /metrics
    tracing_enabled: bool = True  # spans are always created (trace ids for correlation)
    # Where spans go. Langfuse is used automatically when LANGFUSE_* keys are set;
    # otherwise any OTLP/HTTP collector (Jaeger, Tempo, an OTel Collector) works here.
    otlp_endpoint: str | None = None  # e.g. http://localhost:4318/v1/traces
    console_traces: bool = False  # print spans to stderr (debugging)
    # Off by default: spans carry stage names, timings, token counts and scores, not
    # questions or answers. When on, only the PII-redacted question is recorded.
    trace_content: bool = False
    store_interactions: bool = True  # audit log of answers (redacted) for feedback/review
    interaction_retention_days: int = Field(default=90, ge=1)  # `kassist retention purge`
    pricing_file: str | None = None  # None = packaged kassist/observability/pricing.toml

    @field_validator("otlp_endpoint", "pricing_file", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(**_COMMON, env_prefix="AUTH_")

    # "api_key": callers present a key; its groups are the retrieval ACL (default).
    # "dev": groups from the X-User-Groups header, caller is admin. Never in production.
    mode: Literal["api_key", "dev"] = "api_key"
    rate_limit_per_minute: int = Field(default=30, ge=0)  # per principal; 0 = off
    # "database": counters in Postgres, correct with several API replicas (default).
    # "memory": per process, exact only with one replica; no database round trip.
    rate_limit_backend: Literal["database", "memory"] = "database"
    key_expiry_days: int = Field(default=90, ge=0)  # new keys; 0 = never expire

    # Company sign-in (ADR-0014). The UI verifies people with the identity provider and
    # exchanges the verified email for a session, proving itself with this shared secret.
    sso_enabled: bool = False
    ui_service_token: SecretStr | None = None  # same value in the UI's environment
    session_secret: SecretStr | None = None  # signs session tokens; >= 32 characters
    session_ttl_hours: float = Field(default=8.0, gt=0, le=24 * 7)
    # New people from these email domains get an account with the default groups on
    # their first sign-in; anyone else needs an admin to add them (`kassist users add`).
    sso_allowed_domains: Annotated[list[str], NoDecode] = Field(default_factory=list)
    sso_auto_provision: bool = True
    sso_default_groups: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["all-staff"]
    )

    @field_validator("sso_allowed_domains", "sso_default_groups", mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("ui_service_token", "session_secret", mode="before")
    @classmethod
    def _blank_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def _sso_is_complete(self) -> AuthSettings:
        if not self.sso_enabled:
            return self
        for name, secret in (
            ("AUTH_UI_SERVICE_TOKEN", self.ui_service_token),
            ("AUTH_SESSION_SECRET", self.session_secret),
        ):
            if secret is None or len(secret.get_secret_value()) < 32:
                raise ValueError(f"AUTH_SSO_ENABLED needs {name} of at least 32 characters")
        if self.sso_auto_provision and not self.sso_allowed_domains:
            # Without a domain list, anyone with any Google/Microsoft account would get in.
            raise ValueError(
                "AUTH_SSO_AUTO_PROVISION needs AUTH_SSO_ALLOWED_DOMAINS (e.g. yourcompany.com)"
            )
        return self

    key_cache_ttl_s: float = Field(default=30.0, ge=0)  # revocation takes effect within this


class Settings(BaseSettings):
    model_config = _COMMON

    app_name: str = "kassist"
    app_env: Environment = Environment.DEV
    log_level: str = "INFO"
    log_json: bool = False

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "kassist_chunks"
    # Qdrant has no authentication unless a key is configured on the server
    # (QDRANT__SERVICE__API_KEY). Set the same value here whenever Qdrant is reachable
    # from anything but this machine.
    qdrant_api_key: SecretStr | None = None
    postgres_dsn: SecretStr = SecretStr("postgresql://kassist:kassist@localhost:5432/kassist")

    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None

    @field_validator("qdrant_api_key", "langfuse_public_key", "langfuse_secret_key", mode="before")
    @classmethod
    def _blank_secret_is_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    llm: LLMSettings = Field(default_factory=LLMSettings)
    providers: ProviderSettings = Field(default_factory=ProviderSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    guardrails: GuardrailSettings = Field(default_factory=GuardrailSettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)

    @property
    def async_postgres_dsn(self) -> str:
        """SQLAlchemy async URL (asyncpg driver) from a plain postgresql:// DSN."""
        dsn = self.postgres_dsn.get_secret_value()
        for prefix in ("postgresql+asyncpg://", "postgresql://", "postgres://"):
            if dsn.startswith(prefix):
                return "postgresql+asyncpg://" + dsn.removeprefix(prefix)
        return dsn  # already another SQLAlchemy URL (e.g. sqlite+aiosqlite in tests)

    @model_validator(mode="after")
    def _no_dev_auth_in_production(self) -> Settings:
        if self.app_env is Environment.PROD and self.auth.mode == "dev":
            raise ValueError(
                "AUTH_MODE=dev trusts a client-supplied groups header and is refused when "
                "APP_ENV=prod. Use AUTH_MODE=api_key."
            )
        return self

    @model_validator(mode="after")
    def _providers_are_configured(self) -> Settings:
        # Fail fast at startup, not on the first user request.
        for name, model in self.llm.targets():
            self.providers.resolve(name, model)
        return self

    @property
    def external_ai_allowed(self) -> bool:
        """False in private mode: nothing about a question may leave the server."""
        return not self.llm.private_mode


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
