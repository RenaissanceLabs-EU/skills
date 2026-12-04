import unittest

from tt_text_judge.preflight import find_hints


class PreflightTests(unittest.TestCase):
    def test_flags_unambiguous_candidates(self):
        text = "Mellan 9–17 ökade priset med 25% till 1.000 kr. Rum nr 4 öppnar 18:30."
        rule_ids = [item["rule_id"] for item in find_hints(text)]
        self.assertIn("PUNC_007", rule_ids)
        self.assertIn("NUM_006", rule_ids)
        self.assertIn("NUM_003", rule_ids)
        self.assertIn("NUM_005", rule_ids)
        self.assertIn("NUM_002", rule_ids)
        self.assertIn("NUM_007", rule_ids)

    def test_flags_compound_candidates(self):
        hints = find_hints("Dess värre är det framförallt fel.")
        evidence = {item["evidence"] for item in hints}
        self.assertIn("dess värre", evidence)
        self.assertIn("framförallt", evidence)

    def test_flags_dotted_abbreviations(self):
        hints = find_hints("Det är bl.a. ett t.ex. och dvs. relevant.")
        evidence = {item["evidence"] for item in hints}
        self.assertIn("bl.a.", evidence)
        self.assertIn("t.ex.", evidence)
        self.assertIn("dvs.", evidence)


if __name__ == "__main__":
    unittest.main()
