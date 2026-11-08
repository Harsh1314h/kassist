"""Provider-agnostic LLM layer.

Application code depends only on `LLMClient`. Which vendor sits behind it is a
configuration decision (see ADR-0002), built by `build_llm`.
"""

from kassist.generation.llm.base import (
    CompletionRequest,
    CompletionResponse,
    LLMClient,
    Message,
    Usage,
)
from kassist.generation.llm.errors import (
    AllProvidersFailedError,
    LLMAuthError,
    LLMBadRequestError,
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
    RetryableLLMError,
)
from kassist.generation.llm.factory import build_llm

__all__ = [
    "AllProvidersFailedError",
    "CompletionRequest",
    "CompletionResponse",
    "LLMAuthError",
    "LLMBadRequestError",
    "LLMClient",
    "LLMError",
    "LLMRateLimitError",
    "LLMUnavailableError",
    "Message",
    "RetryableLLMError",
    "Usage",
    "build_llm",
]
