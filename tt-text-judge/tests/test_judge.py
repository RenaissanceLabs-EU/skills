import unittest

from tt_text_judge.judge import JudgmentError, TTJudge, pearson


class FakeProvider:
    model = "fake-model"

    def __init__(self, responses):
        self.responses = iter(responses)

    def judge(self, instructions, input_text, schema):
        return next(self.responses)


def response(score, evidence="25%"):
    dimensions = [
        "general_style",
        "abbreviations",
        "compounds",
        "inflection",
        "numbers",
        "punctuation",
    ]
    return {
        "summary": "Kort sammanfattning.",
        "dimensions": [
            {"id": item, "score": score, "rationale": "Motivering."}
            for item in dimensions
        ],
        "issues": [
            {
                "rule_id": "NUM_006",
                "severity": "major",
                "confidence": 0.9,
                "evidence": evidence,
                "explanation": "Skriv ut procent.",
                "suggestion": "25 procent",
            }
        ],
        "revised_text": "Andelen var 25 procent.",
    }


class JudgeTests(unittest.TestCase):
    def test_computes_score_locally(self):
        judge = TTJudge(FakeProvider([response(3)]))
        result = judge.evaluate("Andelen var 25%.")
        self.assertEqual(75.0, result["score"]["overall_0_to_100"])
        self.assertEqual("bra", result["score"]["verdict"])
        self.assertEqual(1, result["issues"][0]["supporting_runs"])
        self.assertEqual("https://tt-spraket.tt.se/siffror/", result["issues"][0]["source_url"])

    def test_ensemble_reports_dispersion_and_support(self):
        judge = TTJudge(FakeProvider([response(2), response(4)]))
        result = judge.evaluate("Andelen var 25%.", runs=2)
        self.assertEqual(75.0, result["score"]["overall_0_to_100"])
        self.assertEqual(25.0, result["score"]["standard_deviation"])
        self.assertEqual(2, result["issues"][0]["supporting_runs"])

    def test_drops_hallucinated_evidence(self):
        judge = TTJudge(FakeProvider([response(3, evidence="finns inte")]))
        result = judge.evaluate("Andelen var 25%.")
        self.assertEqual([], result["issues"])
        self.assertTrue(result["warnings"])

    def test_rejects_missing_dimension(self):
        bad = response(3)
        bad["dimensions"].pop()
        judge = TTJudge(FakeProvider([bad]))
        with self.assertRaises(JudgmentError):
            judge.evaluate("Andelen var 25%.")

    def test_pearson(self):
        self.assertAlmostEqual(1.0, pearson([1, 2, 3], [2, 4, 6]))


if __name__ == "__main__":
    unittest.main()
