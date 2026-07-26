from __future__ import annotations

import csv
import hashlib
import re
from datetime import datetime
from pathlib import Path

from constants import OUTPUT_COLUMNS, QUESTION_COLUMNS


def generate_identifier() -> str:
    now = datetime.now()
    digest = hashlib.md5(now.isoformat().encode()).hexdigest()[-6:]
    return f"{now:%Y%m%d}_{digest}"


def safe_model_name(model: str) -> str:
    name = model.rsplit("/", 1)[-1].replace(".", "-")
    return re.sub(r"[^A-Za-z0-9+_-]+", "-", name).strip("-")


def output_paths(
    outdir: Path, model: str, run_identifier: str
) -> tuple[Path, Path]:
    filename = f"Climate_{safe_model_name(model)}_{run_identifier}.csv"
    return outdir / filename, outdir / "history" / filename


def status_value(value: object) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return 0


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def create_dataset(
    question_path: Path, rounds: int
) -> list[dict[str, object]]:
    columns, questions = read_csv(question_path)
    missing = [column for column in QUESTION_COLUMNS if column not in columns]
    if missing:
        raise ValueError(f"Question file is missing columns: {missing}")

    data: list[dict[str, object]] = []
    for round_number in range(1, rounds + 1):
        for question in questions:
            row = {column: question.get(column, "") for column in QUESTION_COLUMNS}
            row.update(
                {
                    "llm_response": "",
                    "llm_answer": "",
                    "llm_confidence": "",
                    "llm_response_length": "",
                    "llm_answer_length": "",
                    "llm_round": round_number,
                    "complete_status": "",
                }
            )
            data.append(row)
    return data


def load_or_create_dataset(
    clean_path: Path,
    history_path: Path,
    question_path: Path,
    rounds: int,
) -> tuple[list[dict[str, object]], int]:
    expected = create_dataset(question_path, rounds)
    source = history_path if history_path.exists() else clean_path
    if not source.exists():
        return expected, 1

    _, existing = read_csv(source)
    existing = existing[: len(expected)]
    if len(existing) < len(expected):
        existing.extend(expected[len(existing) :])

    for index, row in enumerate(existing):
        for column in OUTPUT_COLUMNS:
            row.setdefault(column, expected[index][column])

    successful_attempts = [
        status_value(row.get("complete_status"))
        for row in existing
        if status_value(row.get("complete_status")) > 0
    ]
    next_attempt = max(successful_attempts) + 1 if successful_attempts else 1
    return existing, next_attempt


def add_history_columns(
    data: list[dict[str, object]], attempt: int
) -> None:
    fields = [
        "response",
        "answer",
        "confidence",
        "response_length",
        "answer_length",
    ]
    for field in fields:
        column = f"_llm_{field}_{attempt}"
        for row in data:
            row.setdefault(column, "")


def _write_csv(
    path: Path, rows: list[dict[str, object]], fields: list[str]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)


def save_dataset(
    data: list[dict[str, object]],
    clean_path: Path,
    history_path: Path,
) -> None:
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    history_fields = list(OUTPUT_COLUMNS)
    for row in data:
        for field in row:
            if field.startswith("_llm_") and field not in history_fields:
                history_fields.append(field)

    _write_csv(history_path, data, history_fields)
    _write_csv(clean_path, data, OUTPUT_COLUMNS)
