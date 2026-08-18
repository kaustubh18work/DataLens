from __future__ import annotations

from typing import Callable, Any


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Callable[..., Any]] = {}

    def register(self, name: str, function: Callable[..., Any]) -> None:
        self._tools[name] = function

    def get(self, name: str) -> Callable[..., Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown analysis tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)
