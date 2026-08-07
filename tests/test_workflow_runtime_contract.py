import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class WorkflowRuntimeContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_writes_solution_to_configured_relpath(self):
        from core.workflow import PipelineWorkflow

        workflow = PipelineWorkflow.__new__(PipelineWorkflow)
        workflow.sandbox_dir = str(self.tmp)
        workflow.solution_relpath = "work/main.py"

        workflow._write_solution_file("print('hello')\n")

        self.assertEqual((self.tmp / "work" / "main.py").read_text(encoding="utf-8"), "print('hello')\n")
        self.assertFalse((self.tmp / "solver.py").exists())

    def test_autoskill_output_cleanup_removes_npz_files_only(self):
        from core.workflow import PipelineWorkflow

        outputs = self.tmp / "outputs"
        outputs.mkdir()
        (outputs / "case_000.npz").write_text("old", encoding="utf-8")
        (outputs / "notes.txt").write_text("keep", encoding="utf-8")
        workflow = PipelineWorkflow.__new__(PipelineWorkflow)
        workflow.sandbox_dir = str(self.tmp)
        workflow.task_format = "autoskill"

        workflow._clear_previous_outputs()

        self.assertFalse((outputs / "case_000.npz").exists())
        self.assertTrue((outputs / "notes.txt").exists())

    def test_autoskill_runtime_contract_is_not_duplicated_in_task_description(self):
        from core.task_adapters import TaskRuntime
        from run_task import _augment_task_description_with_runtime_layout

        runtime = TaskRuntime(
            task_format="autoskill",
            sandbox_dir=str(self.tmp),
            data_layout="TASK FORMAT: AutoSkill standard task.\nOUTPUT CONTRACT: outputs/{case_id}.npz",
        )

        task_description = "Original README content"
        augmented = _augment_task_description_with_runtime_layout(task_description, runtime, str(self.tmp))

        self.assertEqual(augmented, task_description)
        self.assertNotIn("RUNTIME CONTRACT", augmented)

    def test_workflow_respects_configured_planner_budget(self):
        from core.workflow_base import WorkflowBase

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: None)))

        workflow = WorkflowBase(
            task_name="demo",
            task_desc="demo",
            sandbox_dir=str(self.tmp),
            python_path=sys.executable,
            client=client,
            model_name="kimi-k3",
            config={
                "paths": {"sandbox_root": str(self.tmp / "snapshots")},
                "pipeline": {"max_retries": 5},
                "agents": {"planner": {"max_tokens": 2048, "max_loops": 1}},
            },
        )

        self.assertEqual(workflow.max_retries, 5)
        self.assertEqual(workflow.planner.max_tokens, 2048)
        self.assertEqual(workflow.planner.max_loops, 1)


if __name__ == "__main__":
    unittest.main()
