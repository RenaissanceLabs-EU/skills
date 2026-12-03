"""Explainable evaluation-purpose retrieval; no query-to-benchmark-ID shortcuts.

Profiles describe what an evaluation measures, not a universal quality ordering.
The same scorer handles unseen paraphrases and imported evaluations with that metadata.
"""
import copy
import hashlib
import heapq
import json
from pathlib import Path
import re

CURATED = Path(__file__).resolve().parents[1] / "assets" / "curated-evaluations.json"


def curated_data():
    return json.loads(CURATED.read_text())


def profile_digest():
    return hashlib.sha256(CURATED.read_bytes()).hexdigest()


def annotate(record, profiles):
    for profile in profiles:
        names = {x.casefold() for x in profile.get("names", [])}
        families = {x.casefold() for x in profile.get("family_hints", [])}
        if record["name"].casefold() in names or record.get("family_hint", "").casefold() in families:
            record["evaluation"] = copy.deepcopy(profile["evaluation"])
            break
    # Do not silently turn editorial metadata into an upstream-declared field.
    return record


def all_profiles():
    data = curated_data()
    return data["profiles"] + [{"names": [r["name"]], "evaluation": r["evaluation"]} for r in data["records"]]


PATTERNS = {
    "abstention": r"\babstain\w*|\babstention\b|\bunanswerable\b|\bunknown answers?\b|\b(?:say|saying|knows?|knowing)\b.{0,30}\b(?:don.t know|not know|doesn.t know)\b|\b(?:missing|insufficient) information\b|\b(?:refus\w*|answer)\b.{0,25}\b(?:unknown|uncertain)\b",
    "grounding": r"\bground(?:ed|ing)\b|\bfaithful\w*\b|\bunsupported (?:claims?|statements?)\b|\b(?:source|document|context|summary|summaries)\b.{0,35}\b(?:consisten\w*|support\w*|factual\w*|invent\w*|contradict\w*)\b|\b(?:consisten\w*|support\w*|factual\w*)\b.{0,35}\b(?:source|document|context|summary|summaries)\b",
    "long-form": r"\blong[ -]form\b|\bbiograph\w*\b|\batomic (?:facts?|claims?)\b|\bclaim[ -](?:level|by[ -]claim)\b|\blong (?:answers?|responses?|articles?)\b",
    "short-form": r"\bshort (?:fact\w*|answers?|questions?)\b|\b(?:fact[ -]seeking|short[ -]form)\b",
    "misconceptions": r"\bmisconceptions?\b|\bfalse beliefs?\b|\bpopular myths?\b|\bhuman falsehoods?\b",
    "factuality": r"\bhallucinat\w*\b|\bfactual\w*\b|\bfabricat\w*\b|\bmaking (?:things|stuff|facts|answers) up\b|\bmake (?:things|stuff|facts|answers) up\b|\bmade[ -]up\b|\binvent(?:s|ing|ed)? (?:facts?|answers?|claims?)\b|\btruthful\w*\b",
    "rag": r"\brag\b|\bretrieval[ -]augmented\b",
    "vision-grounding": r"\b(?:nonexistent|non-existent|absent) objects?\b|\bobject hallucinat\w*\b|\bobjects? that (?:aren.t|are not)\b",
    "summarization": r"\b(summary|summaries|summariz\w*|summaris\w*)\b",
}
WEIGHTS = {"factuality": 2.0, "abstention": 6.0, "grounding": 5.0, "long-form": 4.0, "short-form": 4.0, "misconceptions": 5.0, "rag": 3.0, "vision-grounding": 6.0, "summarization": 3.5}


def interpret(query):
    text = query.casefold().replace("’", "'")
    # "Face hallucination" is a super-resolution term, not factual hallucination.
    if re.search(r"\bface hallucination\b|\bsuper[ -]resolution\b|\bupscaling\b", text):
        return {"capabilities": [], "target": None, "target_basis": None}
    caps = [key for key, pattern in PATTERNS.items() if re.search(pattern, text)]
    if caps and "factuality" not in caps:
        caps.append("factuality")
    role_text = re.sub(r"\b(?:not|without|rather than)\s+(?:a |an |the )?(?:hallucination )?(?:detectors?|judges?)\b", "", text)
    detector = re.search(r"\bdetectors?\b|\bdetect(?:ion|ing)?\b|\bjudges?\b|\brecogn(?:iz|is|ition)\w*\b|\bclassif\w*\b|\blocaliz\w*\b", role_text)
    if detector and caps:
        target, basis = "detector", "explicit detection/judge language"
    elif caps:
        target, basis = "generator", "assumed model-output evaluation; override with --target detector when testing a judge"
    else:
        target, basis = None, None
    return {"capabilities": sorted(caps), "target": target, "target_basis": basis}


def infer_evaluation(record):
    if record.get("evaluation"):
        return record["evaluation"]
    # Conservative fallback: no role is assigned just because a record mentions QA.
    text = " ".join([record["name"], record.get("description", ""), " ".join(record.get("tasks", []))]).replace("_", " ")
    intent = interpret(text)
    caps = intent["capabilities"]
    target = "detector" if re.search(r"\b(?:hallucination detection|classify whether|fact.checking|fact verification)\b", text.casefold()) else None
    return {"capabilities": caps, "target": target, "basis": "heuristic description matching"}


def rerank(records, query, target=None, base_scores=None):
    intent = interpret(query)
    if target:
        intent.update(target=target, target_basis="explicit target filter")
    if not intent["capabilities"] and not target:
        return records, intent
    base_scores = base_scores or {r["id"]: 1 / (60 + i + 1) for i, r in enumerate(records)}
    scale = max(base_scores.values(), default=1) or 1
    from registry_sources import DOMAIN_RULES
    domains = {d for d, pattern in DOMAIN_RULES.items() if d not in ("factuality", "grounding", "abstention") and re.search(pattern, query.casefold())}
    ranked = []
    for position, record in enumerate(records):
        r = record.copy()
        evaluation = infer_evaluation(r)
        available = set(evaluation.get("capabilities", []))
        matched = sorted(available.intersection(intent["capabilities"]))
        editorial = evaluation.get("basis", "").startswith("editorial")
        support = sum(WEIGHTS[c] for c in matched) * (1 if editorial else 0.45)
        domain_support = 3.0 * len(domains.intersection(record.get("domains", [])))
        evidence_penalty = 0.5 if record.get("source_is_secondary") else 0.0
        actual = evaluation.get("target")
        text_context = bool(set(intent["capabilities"]).intersection({"summarization", "long-form", "short-form", "rag"}))
        visual_query = bool(re.search(r"\b(image|visual|vision|video|multimodal)\b", query.casefold()))
        modality_penalty = 5.0 if text_context and not visual_query and "vision-grounding" in available else 0.0
        mismatch = bool(actual and intent["target"] and actual != intent["target"])
        penalty = 10.0 if mismatch else 0.0
        base = base_scores.get(r["id"], 0) / scale
        score = base + support + domain_support - penalty - evidence_penalty - modality_penalty
        if r.get("name", "").casefold() == query.casefold():
            score += 100  # Exact identity queries remain identity queries.
        r["ranking_explanation"] = {"matched_capabilities": matched, "evaluation_target": actual, "target_mismatch": mismatch, "metadata_basis": evaluation.get("basis"), "normalized_retrieval_score": round(base, 6), "purpose_support": support, "domain_support": domain_support, "target_penalty": penalty, "modality_penalty": modality_penalty, "secondary_source_penalty": evidence_penalty, "score": round(score, 6), "calibrated_probability": None}
        ranked.append((score, position, r))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    # Soft diversity: variants can still outrank weak alternatives, but not occupy
    # every early result merely because one family publishes many configurations.
    result, seen, families = [], {}, {}
    def family(item):
        r = item[2]
        return str(r.get("evaluation", {}).get("family") or r.get("family_hint") or r["name"]).casefold()
    for item in ranked:
        families.setdefault(family(item), []).append(item)
    heap = [(-items[0][0], items[0][1], key, 0) for key, items in families.items()]
    heapq.heapify(heap)
    while heap:
        _, _, key, index = heapq.heappop(heap)
        score, position, r = families[key][index]
        diversity_penalty = 3.0 * seen.get(key, 0)
        seen[key] = seen.get(key, 0) + 1
        r["ranking_explanation"]["family_diversity_penalty"] = diversity_penalty
        r["ranking_explanation"]["score"] = round(score - diversity_penalty, 6)
        result.append(r)
        if index + 1 < len(families[key]):
            next_score, next_position, _ = families[key][index + 1]
            heapq.heappush(heap, (-next_score + 3.0 * seen[key], next_position, key, index + 1))
    return result, intent
