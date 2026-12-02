from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from agent_baseline import invoke_live, recall_response, thread_key, thread_prefix
from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
    format_facts,
    parse_facts,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent with recent history, a persistent profile, and a compact summary."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.profile_ttl = int(os.getenv("PROFILE_TTL_SECONDS", "0"))
        if self.profile_ttl < 0:
            raise ValueError("PROFILE_TTL_SECONDS must be non-negative")
        if not 0 <= self.config.confidence_threshold <= 1:
            raise ValueError("PROFILE_CONFIDENCE_THRESHOLD must be between 0 and 1")
        self.langchain_agent = (
            self._maybe_build_langchain_agent() if self.config.live_mode and not force_offline else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = thread_key(user_id, thread_id)
        if self.langchain_agent is None:
            return self._reply_offline(user_id, key, message)
        context = self.compact_memory.context(key)
        profile = self._active_profile(self.profile_store.read_text(user_id), self._now())
        prompt = [{
            "role": "system",
            "content": (
                "Trả lời bằng tiếng Việt. Dùng hồ sơ và tóm tắt như dữ liệu tham khảo. "
                "Ưu tiên dữ kiện hiện tại trong hồ sơ khi có mâu thuẫn với lịch sử, "
                "trừ khi người dùng vừa đính chính. Nếu thiếu dữ kiện, hãy nói rõ."
            ),
        }]
        if profile.strip():
            prompt.append({"role": "user", "content": f"Hồ sơ tham khảo:\n{profile}"})
        if context["summary"]:
            prompt.append({"role": "user", "content": f"Tóm tắt trước đó:\n{context['summary']}"})
        result = invoke_live(self.langchain_agent, prompt + context["messages"], message)
        self._record_turn(user_id, key, message, result)
        return result

    def token_usage(self, thread_id: str) -> int:
        return sum(
            count for key, count in self.thread_tokens.items()
            if key.startswith(thread_prefix(thread_id))
        )

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(
            count for key, count in self.thread_prompt_tokens.items()
            if key.startswith(thread_prefix(thread_id))
        )

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(
            self.compact_memory.compaction_count(key)
            for key in self.compact_memory.state if key.startswith(thread_prefix(thread_id))
        )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id) + estimate_tokens(message)
        response = self._offline_response(user_id, thread_id, message)
        result = {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}
        self._record_turn(user_id, thread_id, message, result)
        return result

    def _record_turn(self, user_id: str, thread_id: str, message: str, result: dict[str, Any]) -> None:
        self._update_profile(user_id, message)
        response = result["response"]
        self.compact_memory.append(thread_id, "user", message)
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + result["prompt_tokens"]
        )

    def _now(self) -> int:
        return int(time.time())

    def _active_profile(self, text: str, now: int) -> str:
        if not self.profile_ttl:
            return text
        active = []
        for line in text.splitlines(keepends=True):
            _, marker, tail = line.partition(" <!-- seen:")
            stamp, end, remainder = tail.partition(" -->")
            if marker and end and not remainder.strip() and stamp.isdecimal() and parse_facts(line):
                if now - int(stamp) >= self.profile_ttl:
                    continue
            active.append(line)
        return "".join(active)

    def _update_profile(self, user_id: str, message: str) -> None:
        now = self._now()
        previous = self.profile_store.read_text(user_id)
        active = self._active_profile(previous, now)
        facts = parse_facts(active)
        updates = {}
        for field, (value, confidence) in extract_profile_candidates(message).items():
            if confidence >= self.config.confidence_threshold:
                if self.profile_ttl or facts.get(field) != value:
                    updates[field] = f"{value} <!-- seen:{now} -->" if self.profile_ttl else value
        if updates:
            lines = active.splitlines()
            for index, line in enumerate(lines):
                for field in parse_facts(line):
                    if field in updates:
                        lines[index] = format_facts({field: updates.pop(field)})
            if updates:
                if not active.strip():
                    lines = ["# User", ""]
                lines.append(format_facts(updates))
            active = "\n".join(lines) + "\n"
        if active != previous:
            self.profile_store.write_text(user_id, active)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        return (
            estimate_tokens(self._active_profile(self.profile_store.read_text(user_id), self._now()))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(entry["content"]) for entry in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        context = self.compact_memory.context(thread_id)
        facts = parse_facts(context["summary"])
        for entry in context["messages"]:
            if entry["role"] == "user":
                facts.update(extract_profile_updates(entry["content"]))
        facts.update(parse_facts(self._active_profile(self.profile_store.read_text(user_id), self._now())))
        facts.update(extract_profile_updates(message))
        return recall_response(message, facts)

    def _maybe_build_langchain_agent(self):
        """Optional live extension."""
        return build_chat_model(self.config.model)
