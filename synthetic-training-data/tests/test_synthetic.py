import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from synthetic_training_data import generate


class Fixtures(unittest.TestCase):
    def test_groups(self):
        rows=list(generate('contrast',3,42))
        self.assertEqual(rows,list(generate('contrast',3,42)))
        self.assertEqual(len(rows),6)
        self.assertEqual(rows[0]['meta'],rows[1]['meta'])
        self.assertNotEqual(rows[0]['output'],rows[1]['output'])

    def test_answers(self):
        for row in generate('preference',50,99):
            _,a,b=map(int,re.findall(r'\d+',row['prompt']))
            self.assertEqual(int(json.loads(row['chosen'])['items']),a+b)
            self.assertNotEqual(int(json.loads(row['rejected'])['items']),a+b)


if __name__=='__main__':
    unittest.main()
