"""Versioned prompt registry.

Prompts live in TOML files next to this module (`answer_v1.toml`, ...), not in Python
strings, so that:

* a prompt change is a reviewable diff with its own version number,
* the active version is configuration (`GEN_ANSWER_PROMPT=answer_v2`) — A/B testing and
  rollback need no code change,
* every answer records which prompt version produced it (for evaluation and tracing).

Templates use `string.Template` (`$context`) rather than `str.format`, so braces in
retrieved documents (JSON, code) can never break or inject into formatting.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib import resources
from string import Template

from kassist.generation.llm import Message


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    name: str
    version: int
    system: str
    user: str
    retry_suffix: str = ""

    @property
    def id(self) -> str:
        return f"{self.name}_v{self.version}"

    def render(self, *, retry: bool = False, **values: str) -> tuple[Message, Message]:
        user = Template(self.user).substitute(values)
        if retry and self.retry_suffix:
            user += self.retry_suffix
        return Message("system", self.system.strip()), Message("user", user.strip())


class PromptNotFoundError(LookupError):
    pass


@cache
def load_prompt(prompt_id: str) -> PromptTemplate:
    resource = resources.files(__name__).joinpath(f"{prompt_id}.toml")
    if not resource.is_file():
        raise PromptNotFoundError(f"No prompt file '{prompt_id}.toml' in {__name__}")
    data = tomllib.loads(resource.read_text(encoding="utf-8"))
    template = PromptTemplate(
        name=data["name"],
        version=int(data["version"]),
        system=data["system"],
        user=data["user"],
        retry_suffix=data.get("retry_suffix", ""),
    )
    if template.id != prompt_id:
        raise ValueError(f"{prompt_id}.toml declares {template.id}; file name and version differ")
    return template
