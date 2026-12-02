from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates, requested_fields
from model_provider import build_chat_model, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def thread_key(user_id: str, thread_id: str) -> str:
    return f"{len(thread_id)}:{thread_id}{user_id}"


def thread_prefix(thread_id: str) -> str:
    return thread_key("", thread_id)


def recall_response(message: str, facts: dict[str, str]) -> str:
    fields = requested_fields(message)
    if not fields:
        return "Mình đã ghi nhận."
    answers = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in fields if key in facts]
    if any(key not in facts for key in fields):
        answers.append("Mình chưa có đủ thông tin đã ghi nhớ.")
    return "\n".join(answers)


def invoke_live(model, context: list[dict[str, str]], message: str) -> dict[str, Any]:
    prompt = [(entry["role"], entry["content"]) for entry in context] + [("user", message)]
    result = model.invoke(prompt)
    usage = getattr(result, "usage_metadata", None) or {}
    return {
        "response": message_text(result),
        "prompt_tokens": sum(estimate_tokens(content) for _, content in prompt),
        "provider_input_tokens": usage.get("input_tokens"),
        "provider_output_tokens": usage.get("output_tokens"),
        "mode": "live",
    }


class BaselineAgent:
    """Offline agent with memory scoped to one user's thread."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = (
            self._maybe_build_langchain_agent() if self.config.live_mode and not force_offline else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = thread_key(user_id, thread_id)
        if self.langchain_agent is None:
            return self._reply_offline(key, message)
        session = self.sessions.setdefault(key, SessionState())
        result = invoke_live(self.langchain_agent, session.messages, message)
        self._record_turn(session, message, result)
        return result

    def token_usage(self, thread_id: str) -> int:
        prefix = thread_prefix(thread_id)
        return sum(state.token_usage for key, state in self.sessions.items() if key.startswith(prefix))

    def prompt_token_usage(self, thread_id: str) -> int:
        prefix = thread_prefix(thread_id)
        return sum(
            state.prompt_tokens_processed for key, state in self.sessions.items() if key.startswith(prefix)
        )

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        facts = {}
        for entry in session.messages:
            if entry["role"] == "user":
                facts.update(extract_profile_updates(entry["content"]))
        facts.update(extract_profile_updates(message))
        response = recall_response(message, facts)
        prompt_tokens = estimate_tokens(message) + sum(
            estimate_tokens(entry["content"]) for entry in session.messages
        )
        result = {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}
        self._record_turn(session, message, result)
        return result

    def _record_turn(self, session: SessionState, message: str, result: dict[str, Any]) -> None:
        response = result["response"]
        session.messages.extend([
            {"role": "user", "content": message},
            {"role": "assistant", "content": response},
        ])
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += result["prompt_tokens"]

    def _maybe_build_langchain_agent(self):
        """Optional live extension."""
        return build_chat_model(self.config.model)
