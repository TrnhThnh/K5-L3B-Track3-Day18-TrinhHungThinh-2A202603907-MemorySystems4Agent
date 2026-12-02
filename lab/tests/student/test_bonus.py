from dataclasses import replace
from types import SimpleNamespace

import pytest

import agent_advanced
import agent_baseline
from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from benchmark import run_live_demo
from config import load_config
from memory_store import parse_facts


@pytest.mark.parametrize(("threshold", "expected"), [(0.7, "Huế"), (0.4, "Busan")])
def test_confidence_controls_persistent_correction(tmp_path, monkeypatch, threshold, expected):
    monkeypatch.delenv("PROFILE_TTL_SECONDS", raising=False)
    config = replace(load_config(), state_dir=tmp_path, confidence_threshold=threshold)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("demo", "learn", "Tôi sống ở Huế.")
    assert parse_facts(agent.profile_store.read_text("demo"))["location"] == "Huế"
    agent.reply("demo", "learn", "Có lẽ tôi sống ở Busan.")

    restarted = AdvancedAgent(config, force_offline=True)
    facts = parse_facts(restarted.profile_store.read_text("demo"))
    assert facts["location"] == expected
    answer = restarted.reply("demo", "recall", "Tôi sống ở đâu?")["response"]
    assert expected in answer
    assert ({"Huế", "Busan"} - {expected}).isdisjoint(answer.split())
    print(f"B1 threshold={threshold}, initial=Huế, after tentative claim={expected}")


def test_decay_refreshes_and_expires_persistently(tmp_path, monkeypatch):
    clock = [100]
    monkeypatch.setattr(AdvancedAgent, "_now", lambda self: clock[0])
    config = replace(load_config(), state_dir=tmp_path)
    monkeypatch.setenv("PROFILE_TTL_SECONDS", "0")
    control = AdvancedAgent(replace(config, state_dir=tmp_path / "control"), force_offline=True)
    monkeypatch.setenv("PROFILE_TTL_SECONDS", "10")
    agent = AdvancedAgent(config, force_offline=True)
    for instance in (agent, control):
        instance.reply("demo", "learn", "Tôi tên là Sao Mai. Tôi sống ở Huế.")
    clock[0] = 105
    agent.reply("demo", "reconfirm", "Tôi sống ở Huế.")
    clock[0] = 110
    agent = AdvancedAgent(config, force_offline=True)
    question = "Tên tôi là gì và tôi đang sống ở đâu?"
    answer = agent.reply("demo", "fresh", question)["response"]
    control_answer = control.reply("demo", "fresh", question)["response"]
    assert "Sao Mai" not in answer and "Huế" in answer
    assert "Sao Mai" in control_answer and "Huế" in control_answer
    assert "name" not in parse_facts(agent.profile_store.read_text("demo"))
    clock[0] = 115
    assert "Huế" not in agent.reply("demo", "fresh2", question)["response"]
    print("B2 disabled: both facts retained; TTL=10: name expired at 110, refreshed location at 115")


def test_live_plumbing_with_fake_provider(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PROFILE_TTL_SECONDS", raising=False)
    config = replace(load_config(), state_dir=tmp_path, live_mode=True, compact_threshold_tokens=35)
    models = []

    class FakeProvider:
        def __init__(self):
            self.calls = []

        def invoke(self, prompt):
            self.calls.append(prompt)
            if any("Hồ sơ tham khảo:" in content and "Sao Mai" in content for _, content in prompt):
                response = "Bạn tên là Sao Mai và sống ở Huế."
            else:
                response = "Chưa đủ dữ kiện."
            return SimpleNamespace(content=response, usage_metadata={"input_tokens": 17, "output_tokens": 4})

    def build(provider_config):
        assert provider_config is config.model
        model = FakeProvider()
        models.append(model)
        return model

    monkeypatch.setattr(agent_baseline, "build_chat_model", build)
    monkeypatch.setattr(agent_advanced, "build_chat_model", build)
    assert BaselineAgent(config, force_offline=True).reply("x", "y", "Chào")["mode"] == "offline"
    assert AdvancedAgent(config, force_offline=True).reply("x", "y", "Chào")["mode"] == "offline"
    assert models == []

    run_live_demo(config)
    output = capsys.readouterr().out
    assert "| Baseline | offline | 0.0 |" in output
    assert "| Baseline | live | 0.0 |" in output
    assert "| Advanced | offline | 1.0 |" in output
    assert "| Advanced | live | 1.0 |" in output
    assert "| 34 | 8 |" in output
    assert len(models) == 2
    assert all(len(model.calls) == 2 for model in models)
    assert len(models[0].calls[-1]) == 1
    assert models[1].calls[-1][0][0] == "system"
    assert sum(role == "user" and content.endswith("đâu?") for role, content in models[1].calls[-1]) == 1

    advanced = AdvancedAgent(config)
    for _ in range(6):
        result = advanced.reply("x", "long", "Dữ liệu hội thoại kỹ thuật. " * 10)
    assert result["mode"] == "live"
    assert advanced.compaction_count("long") > 0
    assert any("Tóm tắt trước đó:" in content for _, content in models[-1].calls[-1])
    assert advanced.prompt_token_usage("long") > result["prompt_tokens"]
    print("B3 fake provider integration (no real model or provider billing)")
    print(output, end="")
