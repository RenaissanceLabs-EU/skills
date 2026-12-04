import json
from importlib import resources
from typing import Any, Dict, List


def load_rubric() -> Dict[str, Any]:
    path = resources.files("tt_text_judge").joinpath("data/rules.json")
    with path.open("r", encoding="utf-8") as handle:
        rubric = json.load(handle)
    _validate_rubric(rubric)
    return rubric


def _validate_rubric(rubric: Dict[str, Any]) -> None:
    dimensions = rubric.get("dimensions", [])
    rules = rubric.get("rules", [])
    dimension_ids = {item["id"] for item in dimensions}
    rule_ids = [item["id"] for item in rules]

    if not dimensions or not rules:
        raise ValueError("Rubriken måste innehålla dimensioner och regler.")
    if len(rule_ids) != len(set(rule_ids)):
        raise ValueError("Regel-id:n måste vara unika.")
    if any(rule["dimension"] not in dimension_ids for rule in rules):
        raise ValueError("En regel hänvisar till en okänd dimension.")

    total_weight = sum(float(item["weight"]) for item in dimensions)
    if abs(total_weight - 1.0) > 1e-9:
        raise ValueError("Dimensionsvikterna måste summera till 1,0.")


def compact_rubric(rubric: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Return only material needed by the judge prompt."""
    return {
        "dimensions": [
            {
                "id": item["id"],
                "title": item["title"],
                "weight": item["weight"],
            }
            for item in rubric["dimensions"]
        ],
        "rules": [
            {
                "id": item["id"],
                "dimension": item["dimension"],
                "summary": item["summary"],
                "applicability": item["applicability"],
                "examples": item.get("examples", []),
            }
            for item in rubric["rules"]
        ],
    }


def response_schema(rubric: Dict[str, Any]) -> Dict[str, Any]:
    dimension_ids = [item["id"] for item in rubric["dimensions"]]
    rule_ids = [item["id"] for item in rubric["rules"]]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["summary", "dimensions", "issues", "revised_text"],
        "properties": {
            "summary": {"type": "string"},
            "dimensions": {
                "type": "array",
                "minItems": len(dimension_ids),
                "maxItems": len(dimension_ids),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "score", "rationale"],
                    "properties": {
                        "id": {"type": "string", "enum": dimension_ids},
                        "score": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 4,
                        },
                        "rationale": {"type": "string"},
                    },
                },
            },
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "rule_id",
                        "severity",
                        "confidence",
                        "evidence",
                        "explanation",
                        "suggestion",
                    ],
                    "properties": {
                        "rule_id": {"type": "string", "enum": rule_ids},
                        "severity": {
                            "type": "string",
                            "enum": ["minor", "major", "critical"],
                        },
                        "confidence": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "evidence": {"type": "string"},
                        "explanation": {"type": "string"},
                        "suggestion": {"type": "string"},
                    },
                },
            },
            "revised_text": {"type": "string"},
        },
    }

