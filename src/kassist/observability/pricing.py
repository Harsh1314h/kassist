"""Per-call LLM cost estimation from a configurable price table."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float


class PriceTable:
    def __init__(self, prices: dict[str, Price]) -> None:
        self._prices = prices

    def lookup(self, provider: str, model: str) -> Price | None:
        return self._prices.get(f"{provider}/{model}") or self._prices.get(f"{provider}/*")

    def cost(
        self, provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> float | None:
        """USD, or None when the model has no price (unknown is not zero)."""
        price = self.lookup(provider, model)
        if price is None:
            return None
        return (
            input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok
        ) / 1_000_000


def parse_prices(text: str) -> PriceTable:
    raw = tomllib.loads(text).get("prices", {})
    prices: dict[str, Price] = {}
    for key, value in raw.items():
        if not (isinstance(value, list) and len(value) == 2):
            raise ValueError(f"pricing: {key!r} must be [input, output] USD per 1M tokens")
        prices[key] = Price(float(value[0]), float(value[1]))
    return PriceTable(prices)


@cache
def load_prices(path: str | None = None) -> PriceTable:
    if path is None:
        text = resources.files(__package__ or "kassist.observability").joinpath("pricing.toml")
        return parse_prices(text.read_text(encoding="utf-8"))
    return parse_prices(Path(path).read_text(encoding="utf-8"))
