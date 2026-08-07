"""Evaluation backends for legacy and AutoSkill task formats."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sandbox import run_cmd


@dataclass
class EvaluationResult:
    """Normalized evaluator result consumed by the workflow."""

    eval_success: bool
    passed: bool
    metrics: dict[str, Any]
    stdout: str = ""
    stderr: str = ""
    raw_result: dict[str, Any] | None = None


class EvalScriptEvaluator:
    """Legacy evaluator that expects eval_script.py to print JSON metrics."""

    def evaluate(self, python_path: str, sandbox_dir: str, output_name: str = "output.npz") -> EvaluationResult:
        ok, stdout, stderr = run_cmd(python_path, sandbox_dir, "eval_script.py", args=[output_name])
        if not ok:
            return EvaluationResult(False, False, {}, stdout=stdout, stderr=stderr)
        try:
            metrics = json.loads(stdout)
        except Exception as exc:
            return EvaluationResult(False, False, {}, stdout=stdout, stderr=f"JSON parse failed: {exc}\n{stderr}")
        return EvaluationResult(True, True, metrics, stdout=stdout, stderr=stderr, raw_result=metrics)


class AutoSkillJudgeEvaluator:
    """Evaluator that delegates to an AutoSkill task's self-contained judge."""

    def __init__(self, task_dir: str):
        self.task_dir = Path(task_dir).resolve()

    def evaluate(self, python_path: str, sandbox_dir: str, output_name: str | None = None) -> EvaluationResult:
        sandbox = Path(sandbox_dir).resolve()
        result_path = sandbox / "judge_result.json"
        judge_path = self.task_dir / "evaluation" / "judge.py"
        cmd = [
            python_path,
            str(judge_path),
            "--submission",
            "outputs",
            "--cases",
            "visible_data/cases.json",
            "--schema",
            "output_schema.json",
            "--metrics",
            str(self.task_dir / "evaluation" / "metrics.json"),
            "--eval-data",
            str(self.task_dir / "evaluation" / "data"),
            "--result",
            str(result_path),
        ]
        try:
            proc = subprocess.run(cmd, cwd=str(sandbox), capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return EvaluationResult(False, False, {}, stderr="TIMEOUT EXPIRED")
        except Exception as exc:
            return EvaluationResult(False, False, {}, stderr=str(exc))

        if not result_path.exists():
            return EvaluationResult(
                False,
                False,
                {},
                stdout=proc.stdout or "",
                stderr=(proc.stderr or "") + "\njudge_result.json was not produced",
            )

        try:
            raw = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return EvaluationResult(
                False,
                False,
                {},
                stdout=proc.stdout or "",
                stderr=(proc.stderr or "") + f"\njudge_result.json parse failed: {exc}",
            )

        status = str(raw.get("status", "")).lower()
        eval_success = proc.returncode in (0, 1) and status in {"pass", "fail"}
        passed = eval_success and status == "pass"
        metrics = flatten_judge_metrics(raw)
        return EvaluationResult(
            eval_success,
            passed,
            metrics,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            raw_result=raw,
        )


def flatten_judge_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """Flatten AutoSkill judge JSON into workflow-friendly scalar metrics."""
    metrics: dict[str, Any] = {}
    status = str(result.get("status", "")).lower()
    metrics["judge_status"] = 1 if status == "pass" else 0

    summary = result.get("summary") or {}
    for key in ("num_cases", "num_passed_cases", "num_failed_cases"):
        if key in summary:
            metrics[key] = summary[key]

    cases = result.get("cases") or []
    multi_case = len(cases) > 1
    primary_score = None
    for case in cases:
        case_id = str(case.get("case_id") or case.get("id") or "")
        for item in case.get("metrics") or []:
            name = str(item.get("name", "metric"))
            key = f"{case_id}.{name}" if multi_case and case_id else name
            value = item.get("value")
            metrics[key] = value
            metrics[f"{key}__passed"] = 1 if item.get("status") == "pass" else 0
            if "threshold" in item:
                metrics[f"{key}__threshold"] = item.get("threshold")
            if "direction" in item:
                metrics[f"{key}__direction"] = item.get("direction")
            if primary_score is None and isinstance(value, (int, float)):
                direction = str(item.get("direction", "higher_is_better"))
                primary_score = -float(value) if direction == "lower_is_better" else float(value)
    if primary_score is not None:
        metrics["_primary_score"] = primary_score
    return metrics
