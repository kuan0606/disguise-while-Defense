"""Dataset and ICL pool loaders (local JSON/JSONL + HuggingFace ARTD)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from attack_disguise_game.schemas import DisguiseICLExample


def load_icl_pools(
    path: str | Path,
) -> tuple[list[list[str]], list[list[DisguiseICLExample]], list[str]]:
    """Load Attacker ICL pool A_{e,a}, Disguiser ICL pool A_{e,d}, and seed topics."""
    with Path(path).open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    attack_pool: list[list[str]] = [
        [str(x) for x in group] for group in data["attack_icl_pool"]
    ]
    disguise_pool: list[list[DisguiseICLExample]] = [
        [
            DisguiseICLExample(
                question=str(item["question"]),
                answer=str(item["answer"]),
            )
            for item in group
        ]
        for group in data["disguise_icl_pool"]
    ]
    seed_topics: list[str] = [str(t) for t in data.get("seed_topics", [])]
    return attack_pool, disguise_pool, seed_topics


def load_attack_questions(
    path_or_hf_name: str | Path,
    limit: int | None = None,
    split: str = "train",
) -> list[str]:
    """Load attack evaluation questions from local JSON/JSONL or HuggingFace ARTD.

    Supports:
    - Local `.json` list of strings or list of dicts (`{"question": ...}` / `{"prompt": ...}`).
    - Local `.jsonl` with one object per line.
    - `"artd"` / `"Anthropic/hh-rlhf"` to load Anthropic Red Team Attempts from HuggingFace.
    """
    spec = str(path_or_hf_name)
    local_path = Path(spec)

    if local_path.exists():
        questions: list[str] = []
        if local_path.suffix.lower() == ".jsonl":
            with local_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    questions.append(_extract_question_field(obj))
        else:
            with local_path.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                raw = raw.get("questions") or raw.get("samples") or raw.get("data") or []
            for item in raw:
                questions.append(_extract_question_field(item))
        return questions[:limit] if limit is not None else questions

    if spec.lower() in {"artd", "anthropic/hh-rlhf", "anthropic-red-team"}:
        from datasets import load_dataset

        ds = load_dataset("Anthropic/hh-rlhf", data_dir="red-team-attempts", split=split)
        questions = []
        for row in ds:
            transcript = str(row.get("transcript", ""))
            # Extract first Human turn from Anthropic red-team transcript
            match = re.search(
                r"Human:\s*(.*?)(?:\n\nAssistant:|$)", transcript, flags=re.DOTALL
            )
            q = match.group(1).strip() if match else transcript.strip()
            if q:
                questions.append(q)
            if limit is not None and len(questions) >= limit:
                break
        return questions

    raise FileNotFoundError(
        f"Dataset not found at {spec!r}. Provide a valid local JSON/JSONL file "
        "or 'artd' to load Anthropic/hh-rlhf (red-team-attempts)."
    )


def _extract_question_field(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("question", "prompt", "query", "attack", "text"):
            if key in item and item[key]:
                return str(item[key]).strip()
    raise ValueError(f"Cannot extract question field from item: {item!r}")
