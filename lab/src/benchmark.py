from __future__ import annotations

import argparse
import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _coverage(answer: str, expected: list[str]) -> float:
    normalized = unicodedata.normalize("NFC", answer).casefold()
    return mean(
        bool(fact.strip()) and unicodedata.normalize("NFC", fact).casefold() in normalized
        for fact in expected
    ) if expected else 0.0


def recall_points(answer: str, expected: list[str]) -> float:
    coverage = _coverage(answer, expected)
    if coverage == 1:
        return 1.0
    return 0.5 if coverage > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    return 5 * _coverage(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {conversation["user_id"] for conversation in conversations}
    initial_size = sum(agent.memory_file_size(user) for user in users)
    threads = []
    recalls = []
    quality = []
    for index, conversation in enumerate(conversations):
        user = conversation["user_id"]
        training = f"{index}:training"
        threads.append(training)
        for message in conversation["turns"]:
            agent.reply(user, training, message)
        for question_index, recall in enumerate(conversation["recall_questions"]):
            thread = f"{index}:recall:{question_index}"
            threads.append(thread)
            answer = agent.reply(user, thread, recall["question"])["response"]
            expected = recall["expected_contains"]
            recalls.append(recall_points(answer, expected))
            quality.append(heuristic_quality(answer, expected))
    return BenchmarkRow(
        agent_name,
        sum(agent.token_usage(thread) for thread in threads),
        sum(agent.prompt_token_usage(thread) for thread in threads),
        mean(recalls) if recalls else 0.0,
        mean(quality) if quality else 0.0,
        sum(agent.memory_file_size(user) for user in users) - initial_size,
        sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    lines = [
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.4f} | {row.response_quality:.4f} | "
            f"{row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    suites = [
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    ]
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        with TemporaryDirectory(prefix="memory-benchmark-") as directory:
            rows = []
            for agent_class in (BaselineAgent, AdvancedAgent):
                name = agent_class.__name__.removesuffix("Agent")
                suite_config = replace(config, state_dir=Path(directory) / name)
                agent = agent_class(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
        print(f"## {title}\n\n{format_rows(rows)}\n")


def run_live_demo(config) -> None:
    if not config.live_mode:
        raise SystemExit("Live demo requires LLM_PROVIDER and its model/credentials. See lab/config/env.example.")
    print("| Agent | Mode | Recall | Prompt tokens (estimate) | Provider input tokens | Provider output tokens |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    with TemporaryDirectory(prefix="memory-live-demo-") as directory:
        for agent_class in (BaselineAgent, AdvancedAgent):
            for mode in ("offline", "live"):
                name = agent_class.__name__.removesuffix("Agent")
                demo_config = replace(config, state_dir=Path(directory) / name / mode)
                try:
                    agent = agent_class(demo_config, force_offline=(mode == "offline"))
                    results = [
                        agent.reply("synthetic", "learn", "Tôi tên là Sao Mai. Tôi sống ở Huế."),
                        agent.reply("synthetic", "recall", "Tên tôi là gì và tôi đang sống ở đâu?"),
                    ]
                except Exception as error:
                    # Provider errors may include request URLs or credentials.
                    raise SystemExit(f"{name}/{mode} failed ({type(error).__name__}).") from None
                score = recall_points(results[-1]["response"], ["Sao Mai", "Huế"])
                estimated = sum(result["prompt_tokens"] for result in results)
                provider_totals = []
                for field in ("provider_input_tokens", "provider_output_tokens"):
                    counts = [result.get(field) for result in results]
                    provider_totals.append(str(sum(counts)) if all(count is not None for count in counts) else "n/a")
                print(f"| {name} | {mode} | {score:.1f} | {estimated} | {' | '.join(provider_totals)} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live-demo", action="store_true",
        help="Compare offline and configured live provider on synthetic data",
    )
    if parser.parse_args().live_demo:
        run_live_demo(load_config(Path(__file__).resolve().parents[2]))
    else:
        main()
