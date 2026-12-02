from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from vi_text import find_known_locations, normalize_text, split_sentences


PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """Store each profile as UTF-8 Markdown."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", user_id):
            raise ValueError("Invalid user ID")
        # Encode uppercase characters so IDs stay distinct on Windows.
        directory = re.sub(r"[A-Z]", lambda match: "~" + match[0].lower(), user_id)
        if re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[0-9]", directory):
            directory = "~_" + directory
        path = self.root_dir / directory / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Profile path escapes its root")
        return path

    def read_text(self, user_id: str) -> str:
        try:
            return self.path_for(user_id).read_bytes().decode("utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_bytes(content.encode("utf-8"))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0


_SPEAKER = r"(?:mình|tôi|em|tớ)"
_FACT_PATTERNS = {
    "name": rf"(?:{_SPEAKER} tên(?: là)?|tên {_SPEAKER} là) (.+)",
    "location": (
        rf"(?:{_SPEAKER} (?:(?:vẫn|đang|hiện(?: tại)?) )?|"
        r"(?:hiện(?: tại)?|giờ|bây giờ) (?:đang )?)"
        r"(?:chuyển (?:(?:sang |đến )?sống ở |đến )|(?:sống |sinh sống )?ở )(.+)"
        r"|(?:nơi ở|chỗ ở)(?: hiện tại)?(?: của (?:mình|tôi))? (?:là|.*?sang) (.+)"
    ),
    "profession": (
        rf"(?:{_SPEAKER} (?:(?:vẫn|đang|hiện(?: tại)?) )?|đang )"
        r"làm (?:nghề )?(.+)"
        r"|(?:nghề(?: nghiệp)?(?: hiện tại)?(?: của (?:mình|tôi))?) (?:thì )?(?:vẫn )?là (.+)"
        r"|(?:giờ|bây giờ) (?:đã )?chuyển sang (?:làm )?(.+)"
    ),
    "response_style": (
        rf"{_SPEAKER} (?:(?:vẫn )?muốn|thích) (?:(?:bạn|style) )?(?:(?:câu )?trả lời|cách giải thích) (.+)"
        r"|(?:hãy|bạn nên) trả lời (.+)"
        r"|style trả lời .*?(?:giữ nguyên|là)[: ]+(.+)"
    ),
    "interests": rf"{_SPEAKER} (?:(?:vẫn |đang )?quan tâm(?: nhiều)? đến|(?:vẫn )?thích) (.+)",
    "favorite_drink": rf"(?:đồ uống yêu thích(?: của {_SPEAKER})? là|{_SPEAKER} thích uống) (.+)",
    "favorite_food": rf"(?:món ăn yêu thích(?: của {_SPEAKER})? là|{_SPEAKER} thích ăn) (.+)",
    "pet": rf"{_SPEAKER} (?:đang )?nuôi (.+)",
}

_FIELD_QUESTIONS = {
    "name": r"\btên\b|\blà ai\b",
    "location": r"nơi ở|chỗ ở|ở đâu|sống ở|đang sống|hiện đang ở|còn ở",
    "profession": r"\bnghề\b|làm gì|công việc",
    "response_style": r"style|kiểu trả lời|cách trả lời",
    "interests": r"quan tâm|sở thích",
    "favorite_drink": r"đồ uống|thích uống",
    "favorite_food": r"món ăn|thích ăn",
    "pet": r"\bnuôi\b|thú cưng",
}


def requested_fields(message: str) -> list[str]:
    """Select fields from recall questions and requests."""
    text = normalize_text(message).casefold()
    if "?" not in text and not re.search(
        r"nhắc lại|tóm tắt|kể lại|là gì|ở đâu|thế nào|tên gì", text
    ):
        return []
    return [field for field, pattern in _FIELD_QUESTIONS.items() if re.search(pattern, text)]


def extract_profile_updates(message: str) -> dict[str, str]:
    return {
        field: value for field, (value, confidence) in extract_profile_candidates(message).items()
        if confidence == 1.0
    }


def extract_profile_candidates(message: str) -> dict[str, tuple[str, float]]:
    """Score direct assertions at 1.0 and explicitly tentative assertions at 0.4."""
    candidates = {}
    for sentence in split_sentences(message):
        if sentence.endswith("?") or requested_fields(sentence):
            continue
        # Commas start independent clauses only when followed by a new assertion.
        clauses = re.split(
            rf"[,;:]\s*(?={_SPEAKER}\b|giờ\b|hiện\b|nhưng\b|nghề\b|nơi ở\b)"
            r"|\s+và\s+(?=đang làm\b)",
            sentence.strip(".! "),
            flags=re.IGNORECASE,
        )
        for clause in clauses:
            tentative = re.match(r"^(?:có lẽ|hình như|có thể|chắc là)\s+", clause, re.IGNORECASE)
            confidence = 0.4 if tentative else 1.0
            if tentative:
                clause = clause[tentative.end():]
            text = clause.casefold()
            if re.search(
                r"chỉ là|câu đùa|\bgiả sử\b|\bnếu\b|\bhay là\b|\bcó thể\b"
                r"|\bđi họp\b|\btạm thời\b|\bđâu\b",
                text,
            ):
                continue
            for field, pattern in _FACT_PATTERNS.items():
                match = re.search(r"\b(?:" + pattern + r")$", clause, re.IGNORECASE)
                if not match:
                    continue
                value = next(group for group in match.groups() if group is not None)
                value = re.split(
                    r"\s+(?:chứ|dù|trong giai đoạn|cho (?:một|startup|công ty)|vì|nhé)\b|,\s*không đổi",
                    value, maxsplit=1, flags=re.IGNORECASE,
                )[0].strip(" ,:;.")
                if re.search(r"\b(?:gì|thế nào|phải không)\b", value, re.IGNORECASE):
                    continue
                if field == "name":
                    value = value.split(",", 1)[0].strip()
                    if value.casefold().startswith("và "):
                        continue
                if field == "location":
                    value = re.split(r"\s+và\s+|,", value, maxsplit=1)[0]
                    locations = find_known_locations(value)
                    if locations and locations[0][1] == 0:
                        value = locations[0][0]
                if field == "profession" and re.match(
                    r"việc\b|ở\b|sống\b|từ xa\b|một\b|benchmark\b|test\b", value.casefold()
                ):
                    continue
                if field == "response_style":
                    if value.casefold().startswith(("còn ", "thêm ", "nữa ")):
                        continue
                    if re.search(r"\bngắn\b|\bgọn\b", value, re.IGNORECASE) and "ngắn gọn" not in value.casefold():
                        value = "ngắn gọn, " + value
                if field == "interests" and (
                    requested_fields(clause) or re.search(r"\b(?:uống|ăn|câu trả lời|cách giải thích)\b", value.casefold())
                ):
                    continue
                if value and confidence >= candidates.get(field, ("", 0.0))[1]:
                    candidates[field] = (value, confidence)
    return candidates


def format_facts(facts: dict[str, str]) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in facts.items())


def parse_facts(text: str) -> dict[str, str]:
    facts = {}
    for line in text.splitlines():
        if line.startswith("- "):
            key, _, value = line[2:].partition(": ")
            if key in PROFILE_FIELDS and value:
                facts[key] = value.partition(" <!-- seen:")[0]
    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts = {}
    excerpts = {}
    for message in messages:
        if message["role"] == "summary":
            facts.update(parse_facts(message["content"]))
            for line in message["content"].splitlines():
                if line.startswith("> "):
                    excerpts.setdefault(line[2:], None)
        elif message["role"] == "user":
            updates = extract_profile_updates(message["content"])
            facts.update(updates)
            if not updates and not requested_fields(message["content"]):
                excerpt = normalize_text(message["content"])[:100].rsplit(" ", 1)[0]
                if excerpt:
                    excerpts.setdefault(excerpt, None)
    lines = [format_facts(facts)] if facts else []
    if max_items > 0:
        lines.extend(f"> {excerpt}" for excerpt in list(excerpts)[-max_items:])
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        context = self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0}
        )
        messages = context["messages"]
        messages.append({"role": role, "content": content})
        overflow = len(messages) - max(0, self.keep_messages)
        tokens = estimate_tokens(context["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if overflow > 0 and tokens > self.threshold_tokens:
            context["summary"] = summarize_messages(
                [{"role": "summary", "content": context["summary"]}, *messages[:overflow]]
            )
            del messages[:overflow]
            context["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        return self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def compaction_count(self, thread_id: str) -> int:
        return self.context(thread_id)["compactions"]
