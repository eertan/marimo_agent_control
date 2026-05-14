import marimo as mo
from typing import Any, Callable, Dict, Optional

class StateRegistry:
    """
    A generic manager that bridges Marimo state with AI Agent tools.
    """
    def __init__(self):
        self._states: Dict[str, Dict[str, Any]] = {}
        self._datasets: Dict[str, Any] = {}

    def register_data(self, name: str, data: Any):
        """Registers a dataset for the agent to inspect."""
        self._datasets[name] = data

    def get_data(self, name: str) -> Any:
        return self._datasets.get(name)

    def register(
        self, 
        key: str, 
        initial_value: Any, 
        description: str,
        on_change: Optional[Callable[[Any], None]] = None
    ):
        """Registers a new state variable or returns existing if already registered."""
        if key in self._states:
            info = self._states[key]
            return info["get"], info["set"]

        get, set_state = mo.state(initial_value)
        
        self._states[key] = {
            "get": get,
            "set": set_state,
            "description": description,
            "on_change": on_change
        }
        return get, set_state

    def get_value(self, key: str) -> Any:
        if key not in self._states:
            raise ValueError(f"State '{key}' not found.")
        return self._states[key]["get"]()

    def set_value(self, key: str, value: Any):
        if key not in self._states:
            raise ValueError(f"State '{key}' not found.")
        
        self._states[key]["set"](value)
        if self._states[key]["on_change"]:
            self._states[key]["on_change"](value)
        return f"Successfully updated {key} to {value}"

    def get_schema(self) -> str:
        """Returns a string description of all controllable states for the LLM."""
        schema = "Available Dashboard Controls:\n"
        for key, info in self._states.items():
            current = info["get"]()
            schema += f"- {key}: {info['description']} (Current value: {current})\n"
        return schema

# Global registry instance
registry = StateRegistry()
