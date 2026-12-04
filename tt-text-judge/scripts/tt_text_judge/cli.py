import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .judge import JudgmentError, TTJudge, pearson
from .provider import OpenAIResponsesProvider, ProviderError
from .report import markdown_report


DEFAULT_MODEL = "gpt-5.6-luna"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tt-judge",
        description="Mät svensk textkvalitet med en källspårbar TT-språket-rubrik.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="Bedöm en textfil eller standard input.")
    score.add_argument("path", nargs="?", default="-", help="Textfil, eller - för standard input.")
    score.add_argument("--text", help="Bedöm text direkt från kommandoraden.")
    _add_model_options(score)
    score.add_argument("--runs", type=int, default=1, help="1–5 oberoende bedömningar.")
    score.add_argument("--max-chars", type=int, default=50000)
    score.add_argument("--json", action="store_true", help="Skriv JSON i stället för Markdown.")
    score.add_argument("-o", "--output", help="Skriv resultatet till en fil.")

    calibrate = subparsers.add_parser(
        "calibrate", help="Jämför modellen med mänskliga 0–100-poäng i JSONL."
    )
    calibrate.add_argument("path", help="JSONL med id, text och human_score.")
    _add_model_options(calibrate)
    calibrate.add_argument("--runs", type=int, default=1)
    calibrate.add_argument("--max-chars", type=int, default=50000)
    calibrate.add_argument("-o", "--output", help="Skriv den fullständiga JSON-rapporten till en fil.")
    return parser


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=os.environ.get("TT_JUDGE_MODEL", DEFAULT_MODEL),
        help="OpenAI-modell (standard: %(default)s).",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("TT_JUDGE_ENDPOINT", "https://api.openai.com/v1/responses"),
        help="Responses API-endpoint.",
    )
    parser.add_argument("--timeout", type=float, default=120.0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        provider = OpenAIResponsesProvider(
            model=args.model,
            endpoint=args.endpoint,
            timeout=args.timeout,
        )
        judge = TTJudge(provider, max_chars=args.max_chars)
        if args.command == "score":
            return _score(args, judge)
        if args.command == "calibrate":
            return _calibrate(args, judge)
        raise AssertionError("Okänt kommando")
    except (JudgmentError, ProviderError, OSError, ValueError) as error:
        print("Fel: {}".format(error), file=sys.stderr)
        return 2


def _score(args: argparse.Namespace, judge: TTJudge) -> int:
    if args.text is not None and args.path != "-":
        raise ValueError("Använd antingen en sökväg eller --text, inte båda.")
    text = args.text if args.text is not None else _read_text(args.path)
    result = judge.evaluate(text, runs=args.runs)
    rendered = (
        json.dumps(result, ensure_ascii=False, indent=2)
        if args.json
        else markdown_report(result)
    )
    _write_output(rendered + "\n", args.output)
    return 0


def _calibrate(args: argparse.Namespace, judge: TTJudge) -> int:
    records = _read_jsonl(args.path)
    predictions = []
    for index, record in enumerate(records, start=1):
        if "text" not in record or "human_score" not in record:
            raise ValueError("Rad {} måste innehålla text och human_score.".format(index))
        human_score = float(record["human_score"])
        if not 0 <= human_score <= 100:
            raise ValueError("human_score på rad {} ligger utanför 0–100.".format(index))
        result = judge.evaluate(str(record["text"]), runs=args.runs)
        predictions.append(
            {
                "id": record.get("id", index),
                "human_score": human_score,
                "judge_score": result["score"]["overall_0_to_100"],
                "absolute_error": round(
                    abs(human_score - result["score"]["overall_0_to_100"]), 2
                ),
            }
        )

    human = [item["human_score"] for item in predictions]
    predicted = [item["judge_score"] for item in predictions]
    errors = [left - right for left, right in zip(predicted, human)]
    correlation = pearson(human, predicted)
    report = {
        "count": len(predictions),
        "metrics": {
            "mae": round(statistics.mean(abs(item) for item in errors), 2),
            "rmse": round(math.sqrt(statistics.mean(item ** 2 for item in errors)), 2),
            "mean_bias_judge_minus_human": round(statistics.mean(errors), 2),
            "pearson_r": None if math.isnan(correlation) else round(correlation, 4),
        },
        "predictions": predictions,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    _write_output(rendered, args.output)
    return 0


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError("Ogiltig JSON på rad {}: {}".format(line_number, error))
        if not isinstance(item, dict):
            raise ValueError("Rad {} är inte ett JSON-objekt.".format(line_number))
        records.append(item)
    if not records:
        raise ValueError("Kalibreringsfilen är tom.")
    return records


def _write_output(text: str, path: Optional[str]) -> None:
    if path:
        Path(path).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    raise SystemExit(main())

