import re
from typing import Dict, List, Pattern, Tuple


Check = Tuple[str, Pattern[str], str]


CHECKS: List[Check] = [
    ("ABBR_001", re.compile(r"(?:\bbl\.\s?a\.|\bbl a\b|\bca\.?|\bm\.\s?fl\.|\bd\.\s?v\.\s?s\.|\betc\.|\bm\.\s?m\.)", re.I), "Möjlig onödig förkortning i löptext."),
    ("ABBR_005", re.compile(r"\b(?:t\.ex\.|s\.k\.|d\.v\.s\.|dvs\.|m\.m\.|o\.s\.v\.)", re.I), "TT undviker punkt i förkortningar och skriver helst ut dessa uttryck."),
    ("NUM_002", re.compile(r"\bnr\.?\s*\d+", re.I), "Skriv normalt 'nummer' i stället för 'nr'."),
    ("NUM_003", re.compile(r"(?<!\d)\d{1,3}(?:\.\d{3})+(?!\d)"), "Möjlig punkt som tusentalsavskiljare."),
    ("NUM_005", re.compile(r"(?<!\w)(?:mkr|mdr|milj|proc|kr)(?!\w)", re.I), "Möjlig ekonomisk förkortning som bör skrivas ut."),
    ("NUM_006", re.compile(r"\d(?:[\d\s,.]*\d)?\s*%"), "Procenttecken i löptext; TT skriver normalt 'procent'."),
    ("NUM_007", re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b"), "Klockslag med kolon; TT använder punkt."),
    ("PUNC_007", re.compile(r"\bmellan\s+\d{1,2}\s*[–-]\s*\d{1,2}\b", re.I), "Skriv 'mellan X och Y', inte 'mellan X–Y'."),
    ("PUNC_007", re.compile(r"(?<!\d)\d+\s*-\s*\d+(?!\d)"), "Möjligt intervall med bindestreck i stället för tankstreck."),
    ("GEN_005", re.compile(r"\bkommer\s+(?!att\b)[a-zåäö]+a\b", re.I), "Kontrollera om infinitivmärket 'att' saknas efter 'kommer'."),
]


JOINED_WORDS = [
    "alltför",
    "dessvärre",
    "gentemot",
    "ibland",
    "ingenstans",
    "tvärtom",
    "återigen",
    "överallt",
]


SPLIT_EXPRESSIONS = [
    "allt fler",
    "efter hand",
    "framför allt",
    "före detta",
    "i dag",
    "i gång",
    "i stället",
    "nu för tiden",
    "till sist",
    "tills vidare",
    "var sin",
    "över huvud taget",
]


def find_hints(text: str) -> List[Dict[str, str]]:
    hints: List[Dict[str, str]] = []
    seen = set()

    for rule_id, pattern, message in CHECKS:
        for match in pattern.finditer(text):
            key = (rule_id, match.start(), match.group(0))
            if key not in seen:
                seen.add(key)
                hints.append(
                    {
                        "rule_id": rule_id,
                        "evidence": match.group(0),
                        "hint": message,
                    }
                )

    lower = text.lower()
    for correct in JOINED_WORDS:
        wrong = " ".join(_candidate_split(correct))
        if wrong and wrong in lower:
            hints.append(
                {
                    "rule_id": "COMP_001",
                    "evidence": wrong,
                    "hint": "Möjlig felaktig särskrivning; TT skriver '{}'.".format(correct),
                }
            )

    for correct in SPLIT_EXPRESSIONS:
        wrong = correct.replace(" ", "")
        if wrong in lower:
            hints.append(
                {
                    "rule_id": "COMP_001",
                    "evidence": wrong,
                    "hint": "Möjlig felaktig sammanskrivning; TT skriver '{}'.".format(correct),
                }
            )
    return hints


def _candidate_split(word: str) -> List[str]:
    known = {
        "alltför": ["allt", "för"],
        "dessvärre": ["dess", "värre"],
        "gentemot": ["gent", "emot"],
        "ibland": ["i", "bland"],
        "ingenstans": ["ingen", "stans"],
        "tvärtom": ["tvärt", "om"],
        "återigen": ["åter", "igen"],
        "överallt": ["över", "allt"],
    }
    return known.get(word, [])
