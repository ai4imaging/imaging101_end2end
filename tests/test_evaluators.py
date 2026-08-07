import json
import shutil
import tempfile
import unittest
from pathlib import Path


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_judge_task(self, status="fail", return_code=1):
        task = self.tmp / "task"
        sandbox = self.tmp / "sandbox"
        (task / "evaluation" / "data").mkdir(parents=True)
        sandbox.mkdir()
        (sandbox / "visible_data").mkdir()
        (sandbox / "visible_data" / "cases.json").write_text(json.dumps({"cases": [{"id": "case_000"}]}), encoding="utf-8")
        (sandbox / "output_schema.json").write_text(json.dumps({"arrays": []}), encoding="utf-8")
        (task / "evaluation" / "metrics.json").write_text("{}", encoding="utf-8")
        judge_code = f"""
import argparse, json, sys
parser = argparse.ArgumentParser()
parser.add_argument('--submission')
parser.add_argument('--cases')
parser.add_argument('--schema')
parser.add_argument('--metrics')
parser.add_argument('--eval-data')
parser.add_argument('--result')
args = parser.parse_args()
payload = {{
    "status": "{status}",
    "summary": {{"num_cases": 1, "num_passed_cases": 1 if "{status}" == "pass" else 0, "num_failed_cases": 0 if "{status}" == "pass" else 1}},
    "cases": [{{"case_id": "case_000", "status": "{status}", "metrics": [
        {{"name": "ncc_vs_ref", "status": "{status}", "value": 0.5, "threshold": 0.9, "direction": "higher_is_better"}}
    ]}}],
}}
open(args.result, 'w', encoding='utf-8').write(json.dumps(payload))
print("{status.upper()}")
sys.exit({return_code})
"""
        (task / "evaluation" / "judge.py").write_text(judge_code, encoding="utf-8")
        return task, sandbox

    def test_autoskill_judge_return_code_one_is_evaluation_failure_not_crash(self):
        from core.evaluators import AutoSkillJudgeEvaluator
        import sys

        task, sandbox = self._write_judge_task(status="fail", return_code=1)
        evaluator = AutoSkillJudgeEvaluator(str(task))

        result = evaluator.evaluate(sys.executable, str(sandbox))

        self.assertTrue(result.eval_success)
        self.assertFalse(result.passed)
        self.assertEqual(result.metrics["ncc_vs_ref"], 0.5)
        self.assertEqual(result.metrics["num_failed_cases"], 1)

    def test_autoskill_judge_return_code_two_is_evaluation_error(self):
        from core.evaluators import AutoSkillJudgeEvaluator
        import sys

        task, sandbox = self._write_judge_task(status="error", return_code=2)
        evaluator = AutoSkillJudgeEvaluator(str(task))

        result = evaluator.evaluate(sys.executable, str(sandbox))

        self.assertFalse(result.eval_success)
        self.assertFalse(result.passed)
        self.assertEqual(result.raw_result["status"], "error")

    def test_eval_script_evaluator_parses_json_stdout(self):
        from core.evaluators import EvalScriptEvaluator
        import sys

        sandbox = self.tmp / "sandbox"
        sandbox.mkdir()
        (sandbox / "eval_script.py").write_text("import json; print(json.dumps({'ncc': 1.0}))\n", encoding="utf-8")

        result = EvalScriptEvaluator().evaluate(sys.executable, str(sandbox))

        self.assertTrue(result.eval_success)
        self.assertTrue(result.passed)
        self.assertEqual(result.metrics, {"ncc": 1.0})


if __name__ == "__main__":
    unittest.main()
