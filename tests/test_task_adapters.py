import json
import shutil
import tempfile
import unittest
from pathlib import Path


class TaskAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_autoskill_task(self):
        task = self.tmp / "auto_task"
        (task / "visible_data" / "cases" / "case_000" / "input_data").mkdir(parents=True)
        (task / "evaluation" / "data" / "cases" / "case_000").mkdir(parents=True)
        (task / "envs").mkdir()
        (task / "README.md").write_text("# Task\n", encoding="utf-8")
        (task / "requirements.txt").write_text("numpy\n", encoding="utf-8")
        (task / "task_manifest.json").write_text(json.dumps({
            "public_bundle": ["README.md", "requirements.txt", "output_schema.json", "visible_data/", "envs/"],
            "submission": {"output_dir": "outputs", "path_template": "outputs/{case_id}.npz"},
        }), encoding="utf-8")
        (task / "output_schema.json").write_text(json.dumps({
            "path_template": "outputs/{case_id}.npz",
            "arrays": [{"key": "recon", "shape": [2, 2], "dtype": ["float64"], "required": True}],
        }), encoding="utf-8")
        (task / "visible_data" / "cases.json").write_text(json.dumps({
            "cases": [{
                "id": "case_000",
                "input_dir": "cases/case_000/input_data",
                "params": "cases/case_000/params_data.json",
                "files": [
                    "cases/case_000/input_data/raw_data.npz",
                    "cases/case_000/params_data.json",
                ],
            }]
        }), encoding="utf-8")
        (task / "visible_data" / "cases" / "case_000" / "params_data.json").write_text("{}", encoding="utf-8")
        (task / "visible_data" / "cases" / "case_000" / "input_data" / "raw_data.npz").write_bytes(b"public")
        (task / "evaluation" / "judge.py").write_text("print('judge')\n", encoding="utf-8")
        (task / "evaluation" / "metrics.json").write_text("{}", encoding="utf-8")
        (task / "evaluation" / "data" / "cases" / "case_000" / "ground_truth.npz").write_bytes(b"private")
        (task / "envs" / "env_manifest.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
        return task

    def test_detects_autoskill_task_format(self):
        from core.task_adapters import detect_task_format

        task = self._make_autoskill_task()

        self.assertEqual(detect_task_format(str(task)), "autoskill")

    def test_detects_legacy_when_autoskill_markers_missing(self):
        from core.task_adapters import detect_task_format

        task = self.tmp / "legacy_task"
        (task / "data").mkdir(parents=True)
        (task / "README.md").write_text("# Legacy\n", encoding="utf-8")

        self.assertEqual(detect_task_format(str(task)), "legacy")

    def test_autoskill_sandbox_copies_public_bundle_only(self):
        from core.task_adapters import AutoSkillTaskAdapter

        task = self._make_autoskill_task()
        sandbox = self.tmp / "sandbox"

        runtime = AutoSkillTaskAdapter(str(task)).setup_sandbox(str(sandbox))

        self.assertEqual(runtime.task_format, "autoskill")
        self.assertEqual(runtime.solution_relpath, "work/main.py")
        self.assertTrue(runtime.skip_eval_generation)
        self.assertTrue((sandbox / "README.md").exists())
        self.assertTrue((sandbox / "visible_data" / "cases.json").exists())
        self.assertTrue((sandbox / "envs" / "env_manifest.json").exists())
        self.assertFalse((sandbox / "evaluation" / "data").exists())
        self.assertFalse((sandbox / "std_code").exists())
        self.assertIn("outputs/{case_id}.npz", runtime.data_layout)
        self.assertIn("recon", runtime.data_layout)

    def test_autoskill_sandbox_refuses_private_bundle_entries(self):
        from core.task_adapters import AutoSkillTaskAdapter

        task = self._make_autoskill_task()
        (task / "std_code").mkdir()
        (task / "std_code" / "solution.py").write_text("secret\n", encoding="utf-8")
        manifest = json.loads((task / "task_manifest.json").read_text(encoding="utf-8"))
        manifest["public_bundle"] += ["evaluation/", "std_code/", "../outside.txt"]
        (task / "task_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        sandbox = self.tmp / "sandbox_private"
        AutoSkillTaskAdapter(str(task)).setup_sandbox(str(sandbox))

        self.assertFalse((sandbox / "evaluation").exists())
        self.assertFalse((sandbox / "std_code").exists())

    def test_autoskill_data_layout_uses_manifest_id_and_visible_paths(self):
        from core.task_adapters import AutoSkillTaskAdapter

        task = self._make_autoskill_task()
        runtime = AutoSkillTaskAdapter(str(task)).setup_sandbox(str(self.tmp / "sandbox_layout"))
        layout = runtime.data_layout

        self.assertIn("cases[].id", layout)
        self.assertIn("case.id=case_000", layout)
        self.assertNotIn("case_id=case_000", layout)
        self.assertIn("input_dir=visible_data/cases/case_000/input_data", layout)
        self.assertIn("params=visible_data/cases/case_000/params_data.json", layout)
        self.assertIn(
            "files=visible_data/cases/case_000/input_data/raw_data.npz, "
            "visible_data/cases/case_000/params_data.json",
            layout,
        )
        self.assertIn('case_id = str(case["id"])', layout)
        self.assertIn('input_dir = visible_root / case["input_dir"]', layout)
        self.assertIn('params_path = visible_root / case["params"]', layout)


if __name__ == "__main__":
    unittest.main()
