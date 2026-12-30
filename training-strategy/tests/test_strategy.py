import json
from pathlib import Path
import subprocess
import sys
import unittest

script=Path(__file__).resolve().parents[1]/'scripts/training_strategy.py'


def plan(*args):
    return json.loads(subprocess.check_output([sys.executable,str(script),*args]))


class StrategyTest(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(plan('Route tickets','--rows','20')['recommendation'],'classifier')
        self.assertEqual(plan('Summarize','--pairs','30')['recommendation'],'DPO')
        self.assertEqual(plan('Answer current prices','--rows','300')['recommendation'],'retrieval')
        self.assertEqual(plan('Extract','--rows','10','--verifier')['recommendation'],'LoRA SFT')
        self.assertEqual(plan('Extract','--rows','10','--verifier','--reward-variation')['recommendation'],'SFT then RL')
        self.assertEqual(plan('Extract','--rows','10','--budget','0')['recommendation'],'baseline')

    def test_compute(self):
        result=plan('Extract','--rows','1200','--gpus','2','--tps','100','--tokens','360000','--price','3','--budget','3')
        self.assertEqual(result['estimated_compute_cost'],6)
        self.assertEqual(result['recommendation'],'reduce scope')


if __name__=='__main__':
    unittest.main()
