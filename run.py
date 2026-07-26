from __future__ import annotations

import argparse
import time
from pathlib import Path

from constants import PROVIDERS
from llm_utils import generate
from prompts import QUESTION_PROMPT, SYSTEM_PROMPT, THINKING_LIMIT
from text_utils import parse_response, validate_response, word_count
from utils import (
    add_history_columns,
    generate_identifier,
    load_or_create_dataset,
    output_paths,
    save_dataset,
    status_value,
)

def run_survey(args: argparse.Namespace) -> tuple[Path, Path, int]:
    question_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    run_identifier = args.identifier or generate_identifier()
    clean_path, history_path = output_paths(
        outdir, args.model, run_identifier
    )
    data, global_attempt = load_or_create_dataset(
        clean_path, history_path, question_path, args.rounds
    )

    system_prompt = SYSTEM_PROMPT
    if any(
        term in args.model.lower() for term in ("thinking", "reasoning")
    ):
        system_prompt += THINKING_LIMIT

    pending = [
        index
        for index, row in enumerate(data)
        if status_value(row.get("complete_status")) <= 0
    ]
    print(
        f"Model={args.model} rows={len(data)} pending={len(pending)} "
        f"attempt={global_attempt}"
    )

    if not pending:
        save_dataset(data, clean_path, history_path)
        _print_summary(clean_path, history_path, 0)
        return clean_path, history_path, 0

    add_history_columns(data, global_attempt)

    for completed_count, row_index in enumerate(pending, 1):
        row = data[row_index]
        last_text = ""
        last_answer = ""
        last_confidence = ""
        provider = ""

        for api_attempt in range(1, args.max_attempts + 1):
            try:
                result = generate(
                    model=args.model,
                    system=system_prompt,
                    prompt=QUESTION_PROMPT.format(question=row["Question"]),
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    provider=args.provider,
                    api_key=args.api_key,
                    base_url=args.base_url,
                    mock=args.mock,
                )
                provider = result.provider
                last_text = result.text.replace("\n", " ").strip()
                last_answer, last_confidence = parse_response(last_text)
                is_valid, answer, confidence = validate_response(
                    last_answer, last_confidence
                )
                if result.completed and is_valid:
                    _write_success(
                        row,
                        last_text,
                        answer,
                        confidence,
                        global_attempt,
                    )
                    break
            except Exception as exc:
                last_text = f"ERROR: {type(exc).__name__}: {exc}"
                if args.verbose:
                    print(last_text)

            if (
                api_attempt < args.max_attempts
                and args.retry_delay > 0
            ):
                time.sleep(args.retry_delay * api_attempt)
        else:
            _write_failure(
                row,
                last_text,
                last_answer,
                last_confidence,
                global_attempt,
            )

        save_dataset(data, clean_path, history_path)
        if (
            completed_count == 1
            or completed_count % args.report_interval == 0
            or completed_count == len(pending)
        ):
            print(
                f"[{completed_count}/{len(pending)}] "
                f"row={row_index} provider={provider or 'error'}"
            )

    incomplete = sum(
        status_value(row.get("complete_status")) <= 0 for row in data
    )
    _print_summary(clean_path, history_path, incomplete)
    return clean_path, history_path, incomplete


def _write_success(
    row: dict[str, object],
    response: str,
    answer: str,
    confidence: str,
    attempt: int,
) -> None:
    row["llm_response"] = response
    row["llm_answer"] = answer
    row["llm_confidence"] = confidence
    row["llm_response_length"] = word_count(response)
    row["llm_answer_length"] = word_count(answer)
    row["complete_status"] = attempt


def _write_failure(
    row: dict[str, object],
    response: str,
    answer: str,
    confidence: str,
    attempt: int,
) -> None:
    row[f"_llm_response_{attempt}"] = response
    row[f"_llm_answer_{attempt}"] = answer
    row[f"_llm_confidence_{attempt}"] = confidence
    row[f"_llm_response_length_{attempt}"] = word_count(response)
    row[f"_llm_answer_length_{attempt}"] = word_count(answer)
    row["complete_status"] = -1


def _print_summary(
    clean_path: Path, history_path: Path, incomplete: int
) -> None:
    print(f"Clean:   {clean_path}")
    print(f"History: {history_path}")
    print(f"Incomplete: {incomplete}")


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Direct climate-question LLM survey"
    )
    parser.add_argument("--model", "-m", default="gpt-4o")
    parser.add_argument("--provider", choices=PROVIDERS, default="auto")
    parser.add_argument(
        "--input",
        "-f",
        default=str(project_root / "data/question_set_main.csv"),
    )
    parser.add_argument(
        "--outdir", "-o", default=str(project_root / "output")
    )
    parser.add_argument("--identifier", "-i")
    parser.add_argument("--rounds", "-r", type=int, default=10)
    parser.add_argument("--temperature", "-t", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--retry-delay", type=float, default=3.0)
    parser.add_argument("--report-interval", type=int, default=17)
    parser.add_argument(
        "--api-key",
        help="Prefer environment variables in shared shells",
    )
    parser.add_argument("--base-url")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if (
        args.rounds < 1
        or args.max_attempts < 1
        or args.report_interval < 1
    ):
        raise SystemExit(
            "rounds, max-attempts, and report-interval must be positive"
        )
    _, _, incomplete = run_survey(args)
    return 1 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
