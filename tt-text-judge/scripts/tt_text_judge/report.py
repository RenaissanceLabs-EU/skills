from typing import Any, Dict, List


def markdown_report(result: Dict[str, Any]) -> str:
    score = result["score"]
    lines: List[str] = [
        "# TT-språklig kvalitetsbedömning",
        "",
        "**Poäng: {}/100 — {}**".format(score["overall_0_to_100"], score["verdict"]),
    ]
    if result["judge"]["runs"] > 1:
        lines.append(
            "\nModellosäkerhet: standardavvikelse {} poäng över {} körningar ({}).".format(
                score["standard_deviation"],
                result["judge"]["runs"],
                ", ".join(str(item) for item in score["run_scores"]),
            )
        )
    lines.extend(["", result["summary"], "", "## Dimensioner", ""])
    for dimension in result["dimensions"]:
        lines.append(
            "- **{}:** {}/4 — {}".format(
                dimension["title"],
                dimension["mean_score_0_to_4"],
                dimension["rationale"],
            )
        )

    lines.extend(["", "## Problem", ""])
    if not result["issues"]:
        lines.append("Inga säkert belagda regelbrott hittades.")
    else:
        for issue in result["issues"]:
            support = ""
            if issue["run_count"] > 1:
                support = " Stöd: {}/{} körningar.".format(
                    issue["supporting_runs"], issue["run_count"]
                )
            lines.extend(
                [
                    "### [{}]({}) · {}".format(
                        issue["rule_id"], issue["source_url"], issue["severity"]
                    ),
                    "",
                    "Regel: {}".format(issue["rule_summary"]),
                    "",
                    "Belägg: `{}`".format(issue["evidence"].replace("`", "\\`")),
                    "",
                    "{} Förslag: **{}** Confidence: {:.0%}.{}".format(
                        issue["explanation"],
                        issue["suggestion"],
                        issue["confidence"],
                        support,
                    ),
                    "",
                ]
            )

    lines.extend(["## Reviderad text", "", result["revised_text"], "", "## Källor", ""])
    for source in result["sources"]:
        lines.append("- [{}]({})".format(source["title"], source["url"]))
    lines.append("")
    lines.append(
        "Rubrikversion: {}. Domänen är TT-stil och språklig kvalitet; bedömningen verifierar inte sakuppgifter.".format(
            result["rubric"]["version"]
        )
    )
    return "\n".join(lines)
