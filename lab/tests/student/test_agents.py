from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    return replace(
        load_config(), state_dir=tmp_path,
        compact_threshold_tokens=100, compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path)
    assert store.read_text("cat") == ""
    path = store.write_text("cat", "Quế và Quế")
    store.write_text("Cat", "Mận")
    assert path.name == "User.md"
    assert store.edit_text("cat", "Quế", "Hồi")
    assert store.read_text("cat") == "Hồi và Quế"
    assert not store.edit_text("cat", "Tiêu", "Muối")
    assert store.read_text("Cat") == "Mận"
    assert store.file_size("cat") == len("Hồi và Quế".encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    memory = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    memory.append("long", "user", "Tôi tên là Hạ Vy.")
    recent = ["Mô tả cấu trúc bộ nhớ. " * 32 + str(index) for index in range(8)]
    for text in recent:
        memory.append("long", "user", text)
    context = memory.context("long")
    assert context["compactions"] > 1
    assert "Hạ Vy" in context["summary"]
    assert context["messages"] == [{"role": "user", "content": text} for text in recent[-2:]]
    assert memory.compaction_count("fresh") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("dev", "learn", "Tôi tên là An Nhiên. Tôi sống ở Jeju.")
        agent.reply("dev", "learn", "Tôi không còn ở Jeju, giờ tôi chuyển sang sống ở Busan.")
        agent.reply("dev", "learn", "Nhắc lại giúp tôi tên và nơi ở hiện tại.")
        agent.reply("dev", "learn", "Tokyo chỉ là nơi tôi đi họp.")
    question = "Tên tôi là gì và tôi đang ở đâu?"
    assert "An Nhiên" in baseline.reply("dev", "learn", question)["response"]
    assert "An Nhiên" not in baseline.reply("dev", "fresh", question)["response"]
    assert "An Nhiên" not in baseline.reply("other", "learn", question)["response"]
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("dev", "fresh", question)["response"]
    assert "An Nhiên" in answer and "Busan" in answer and "Jeju" not in answer
    assert "Tokyo" not in answer
    assert "Busan" not in restarted.reply("other", "fresh", question)["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(15):
        message = "Thông tin tham chiếu về thiết kế bộ nhớ. " * 30 + str(index)
        baseline.reply("dev", "long", message)
        advanced.reply("dev", "long", message)
    assert baseline.token_usage("long") == advanced.token_usage("long")
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
