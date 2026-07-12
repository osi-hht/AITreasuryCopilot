# agentic/registry.py
from typing import Callable, Dict, Any, Optional, Tuple


class ToolRegistry:
    """
    Minimal registry for named tools. Each tool is a callable plus optional simple schema/metadata.
    """

    def __init__(self):
        self._tools: Dict[str, Tuple[Callable[..., Any],
                                     Optional[Dict[str, Any]]]] = {}

    def register(self, name: str, func: Callable[..., Any], schema: Optional[Dict[str, Any]] = None):
        """
        Register a callable under `name`. Schema is optional metadata (for docs/validation later).
        """
        if name in self._tools:
            raise KeyError(f"Tool '{name}' already registered")
        self._tools[name] = (func, schema or {})

    def tools(self):
        """Return registered tool names and schemas."""
        return {n: s for n, (_, s) in self._tools.items()}

    def call(self, name: str, /, *args, **kwargs):
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found")
        func, _ = self._tools[name]
        return func(*args, **kwargs)

    def get(self, name: str):
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found")
        return self._tools[name][0]
