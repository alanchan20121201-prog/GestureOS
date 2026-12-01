from __future__ import annotations

from gestureos.config_store.models import AppConfig
from gestureos.types import Action


class ActionMapper:
    """Resolves a gesture to the highest-priority enabled binding."""

    def __init__(self, config: AppConfig) -> None:
        self._bindings = config.bindings

    def set_config(self, config: AppConfig) -> None:
        self._bindings = config.bindings

    def resolve(self, gesture: str) -> Action | None:
        matches = [b for b in self._bindings if b.enabled and b.gesture == gesture]
        if not matches:
            return None
        binding = max(matches, key=lambda b: b.priority)
        return Action(
            gesture=gesture,
            action=binding.action,
            params=dict(binding.params),
            binding_priority=binding.priority,
            require_confirm=binding.require_confirm,
            cooldown_ms=binding.cooldown_ms,
        )
