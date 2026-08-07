import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class VenvEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_venv_python_path_is_platform_specific(self):
        from code_cleaner.environment import VenvEnvManager

        manager = VenvEnvManager(envs_dir=str(self.tmp / "envs"))

        with mock.patch("sys.platform", "win32"):
            self.assertTrue(manager.get_python_path("task_demo").endswith("task_demo\\Scripts\\python.exe"))

        with mock.patch("sys.platform", "linux"):
            self.assertTrue(manager.get_python_path("task_demo").endswith("task_demo/bin/python"))

    def test_resolves_autoskill_env_manifest_python_for_platform(self):
        from code_cleaner.environment import resolve_autoskill_env_python

        task = self.tmp / "task"
        win_python = task / "envs" / "runtime" / ".venv" / "Scripts" / "python.exe"
        posix_python = task / "envs" / "runtime" / ".venv-posix" / "bin" / "python"
        win_python.parent.mkdir(parents=True)
        posix_python.parent.mkdir(parents=True)
        win_python.write_text("", encoding="utf-8")
        posix_python.write_text("", encoding="utf-8")
        (task / "envs").mkdir(exist_ok=True)
        (task / "envs" / "env_manifest.json").write_text(json.dumps({
            "default_env": "runtime",
            "envs": {
                "runtime": {
                    "kind": "venv",
                    "python": {
                        "windows": "envs/runtime/.venv/Scripts/python.exe",
                        "posix": "envs/runtime/.venv-posix/bin/python",
                    },
                    "requirements": "envs/runtime/requirements.txt",
                }
            },
        }), encoding="utf-8")

        self.assertEqual(
            Path(resolve_autoskill_env_python(str(task), platform_key="windows")),
            win_python.resolve(),
        )
        self.assertEqual(
            Path(resolve_autoskill_env_python(str(task), platform_key="posix")),
            posix_python.resolve(),
        )

    def test_autoskill_env_python_preserves_venv_symlink_path(self):
        from code_cleaner.environment import resolve_autoskill_env_python

        task = self.tmp / "task"
        (task / "envs").mkdir(parents=True)
        (task / "envs" / "env_manifest.json").write_text(json.dumps({
            "default_env": "runtime",
            "envs": {
                "runtime": {
                    "python": {"posix": "envs/runtime/.venv-posix/bin/python"},
                }
            },
        }), encoding="utf-8")

        with mock.patch("pathlib.Path.resolve", side_effect=AssertionError("must not dereference venv python")):
            python_path = resolve_autoskill_env_python(str(task), platform_key="posix", require_exists=False)

        normalized = python_path.replace("\\", "/")
        self.assertIn(".venv-posix", normalized)
        self.assertTrue(normalized.endswith("envs/runtime/.venv-posix/bin/python"))

    def test_venv_create_uses_python_module_venv(self):
        from code_cleaner.environment import VenvEnvManager

        manager = VenvEnvManager(envs_dir=str(self.tmp / "envs"), python_executable="pybase")
        expected_python = Path(manager.get_python_path("demo"))

        with mock.patch.object(manager, "_run_cmd", return_value=(True, "", "")) as run_cmd, \
             mock.patch("os.path.isfile", return_value=True):
            created = manager.create_env("demo")

        self.assertEqual(Path(created), expected_python)
        run_cmd.assert_called_once()
        self.assertEqual(run_cmd.call_args.args[0][:3], ["pybase", "-m", "venv"])


if __name__ == "__main__":
    unittest.main()
