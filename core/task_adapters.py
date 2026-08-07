"""Task format adapters for sandbox setup and runtime contracts."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .evaluators import AutoSkillJudgeEvaluator


@dataclass
class TaskRuntime:
    """Runtime contract returned by a task adapter."""

    task_format: str
    sandbox_dir: str
    task_dir: str | None = None
    solution_relpath: str = "solver.py"
    skip_eval_generation: bool = False
    data_layout: str = ""
    output_contract: dict[str, Any] | None = None
    evaluator: Any = None
    meta_data: dict[str, Any] | None = None


def detect_task_format(task_dir: str | None, explicit: str | None = None) -> str:
    """Return 'autoskill' or 'legacy' for a task directory."""
    if explicit and explicit != "auto":
        value = explicit.lower()
        if value not in {"legacy", "autoskill"}:
            raise ValueError(f"Unsupported task format: {explicit}")
        return value
    if not task_dir:
        return "legacy"
    root = Path(task_dir)
    markers = [
        root / "task_manifest.json",
        root / "output_schema.json",
        root / "visible_data" / "cases.json",
        root / "evaluation" / "judge.py",
    ]
    return "autoskill" if all(path.exists() for path in markers) else "legacy"


def get_task_adapter(task_info: dict[str, Any]):
    """Instantiate the adapter requested by task_info."""
    task_dir = task_info.get("task_dir")
    task_format = detect_task_format(task_dir, task_info.get("task_format"))
    if task_format == "autoskill":
        return AutoSkillTaskAdapter(str(task_dir))
    return LegacyTaskAdapter(str(task_dir) if task_dir else None)


class LegacyTaskAdapter:
    """Adapter for the repository's original structured task format."""

    def __init__(self, task_dir: str | None):
        self.task_dir = task_dir

    def setup_sandbox(self, sandbox_dir: str) -> TaskRuntime:
        meta_data = setup_legacy_task_sandbox(self.task_dir, sandbox_dir) if self.task_dir else {}
        return TaskRuntime(
            task_format="legacy",
            task_dir=self.task_dir,
            sandbox_dir=str(Path(sandbox_dir).resolve()),
            solution_relpath="solver.py",
            skip_eval_generation=False,
            meta_data=meta_data,
        )


class AutoSkillTaskAdapter:
    """Adapter for AutoSkill standard tasks with native judge.py evaluation."""

    def __init__(self, task_dir: str):
        self.task_dir = Path(task_dir).resolve()
        self.task_manifest = _read_json(self.task_dir / "task_manifest.json", default={})
        self.output_schema = _read_json(self.task_dir / "output_schema.json", default={})
        self.cases = _read_json(self.task_dir / "visible_data" / "cases.json", default={"cases": []})

    def setup_sandbox(self, sandbox_dir: str) -> TaskRuntime:
        sandbox = Path(sandbox_dir).resolve()
        sandbox.mkdir(parents=True, exist_ok=True)
        (sandbox / "work").mkdir(exist_ok=True)
        (sandbox / "outputs").mkdir(exist_ok=True)
        (sandbox / "checkpoints").mkdir(exist_ok=True)

        public_bundle = self.task_manifest.get("public_bundle") or [
            "README.md",
            "requirements.txt",
            "output_schema.json",
            "visible_data/",
            "envs/",
        ]
        for item in public_bundle:
            self._copy_public_item(str(item), sandbox)

        return TaskRuntime(
            task_format="autoskill",
            task_dir=str(self.task_dir),
            sandbox_dir=str(sandbox),
            solution_relpath="work/main.py",
            skip_eval_generation=True,
            data_layout=self._build_data_layout(),
            output_contract=self.output_schema,
            evaluator=AutoSkillJudgeEvaluator(str(self.task_dir)),
            meta_data={},
        )

    def _copy_public_item(self, item: str, sandbox: Path) -> None:
        rel = item.replace("\\", "/").strip("/")
        if not rel:
            return
        parts = rel.split("/")
        if ".." in parts or Path(rel).is_absolute():
            return
        if parts[0] in {"evaluation", "std_code"}:
            return
        if any(part.startswith(".venv") for part in parts):
            return
        src = self.task_dir / rel
        if not src.exists():
            return
        dst = sandbox / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return
        if rel == "envs":
            manifest = src / "env_manifest.json"
            if manifest.exists():
                (dst).mkdir(parents=True, exist_ok=True)
                shutil.copy2(manifest, dst / "env_manifest.json")
            return
        ignore = shutil.ignore_patterns(".venv", ".venv-posix", "__pycache__", "*.pyc")
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=ignore)

    def _build_data_layout(self) -> str:
        def visible_path(rel_path: Any) -> str:
            rel = str(rel_path or "").replace("\\", "/").strip("/")
            if not rel:
                return ""
            if rel.startswith("visible_data/"):
                return rel
            return f"visible_data/{rel}"

        path_template = (
            (self.output_schema.get("submission") or {}).get("path_template")
            or self.output_schema.get("path_template")
            or "outputs/{case_id}.npz"
        )
        case_lines = []
        for case in self.cases.get("cases", []):
            case_id = case.get("id", "case")
            input_dir = visible_path(case.get("input_dir", ""))
            params = visible_path(case.get("params", ""))
            files = ", ".join(visible_path(path) for path in (case.get("files", []) or []))
            case_lines.append(
                f"- case.id={case_id}, input_dir={input_dir}, params={params}, files={files}"
            )
        array_lines = []
        for spec in self.output_schema.get("arrays", []):
            array_lines.append(
                f"- key='{spec.get('key')}', shape={spec.get('shape')}, dtype={spec.get('dtype')}, required={spec.get('required', True)}"
            )
        return (
            "TASK FORMAT: AutoSkill standard task.\n"
            "ENTRYPOINT: write the complete solution in work/main.py.\n"
            "READABLE PUBLIC FILES: README.md, requirements.txt, output_schema.json, visible_data/.\n"
            "PRIVATE FILES ARE FORBIDDEN: do not read evaluation/, evaluation/data/, std_code/, or ground truth files.\n"
            "CASE MANIFEST: visible_data/cases.json. Iterate every case in cases[].\n"
            "CASE FIELD CONTRACT: cases[].id is the case id; there is no cases[].case_id field. "
            "cases[].input_dir, cases[].params, and cases[].files[] are relative to visible_data/.\n"
            "CANONICAL CASE LOADING SNIPPET:\n"
            "```python\n"
            "visible_root = Path(\"visible_data\")\n"
            "case_id = str(case[\"id\"])\n"
            "input_dir = visible_root / case[\"input_dir\"]\n"
            "params_path = visible_root / case[\"params\"]\n"
            "raw_path = input_dir / \"raw_data.npz\"\n"
            "```\n"
            + "CASES:\n"
            + ("\n".join(case_lines) if case_lines else "- no cases listed")
            + "\nOUTPUT CONTRACT: create outputs/ and save one npz per case using "
            + path_template
            + ".\nREQUIRED OUTPUT ARRAYS:\n"
            + ("\n".join(array_lines) if array_lines else "- no arrays listed")
        )


def setup_legacy_task_sandbox(task_dir: str, sandbox_dir: str) -> dict:
    """Build sandbox from the original structured task directory."""
    task_dir = os.path.abspath(task_dir)
    sandbox_dir = os.path.abspath(sandbox_dir)
    data_dst = os.path.join(sandbox_dir, "data")
    os.makedirs(data_dst, exist_ok=True)

    data_src = os.path.join(task_dir, "data")
    meta_data: dict[str, Any] = {}
    data_info: dict[str, Any] = {}
    gt_filenames = {"ground_truth.npz", "baseline_reference.npz", "ground_truth.npy"}

    if os.path.isdir(data_src):
        for item in sorted(os.listdir(data_src)):
            src = os.path.join(data_src, item)
            if item in gt_filenames:
                dst = os.path.join(sandbox_dir, item)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    print(f"  Copied {item} -> sandbox root (solver-isolated)")
            elif os.path.isdir(src):
                dst = os.path.join(data_dst, item)
                if not os.path.exists(dst):
                    shutil.copytree(src, dst)
                    print(f"  Copied dir {item}/ -> data/{item}/")
            else:
                dst = os.path.join(data_dst, item)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    print(f"  Copied {item} -> data/{item}")

    for gt_name in gt_filenames:
        gt_in_data = os.path.join(data_dst, gt_name)
        if os.path.exists(gt_in_data):
            os.remove(gt_in_data)
            print(f"  Removed leftover {gt_name} from data/ (solver isolation)")
    legacy_gt = os.path.join(data_dst, "gt_output.npy")
    if os.path.exists(legacy_gt):
        os.remove(legacy_gt)
        print("  Removed leftover gt_output.npy from data/ (solver isolation)")

    gt_keys_path = os.path.join(data_dst, "gt_keys.json")
    if not os.path.exists(gt_keys_path):
        for npz_name in ["ground_truth.npz", "baseline_reference.npz"]:
            npz_path = os.path.join(sandbox_dir, npz_name)
            if os.path.exists(npz_path):
                npz = np.load(npz_path)
                keys = list(npz.keys())
                if keys:
                    gt_keys_info = {
                        "source": npz_name,
                        "keys": {k: {"shape": list(npz[k].shape), "dtype": str(npz[k].dtype)} for k in keys},
                    }
                    with open(gt_keys_path, "w", encoding="utf-8") as f:
                        json.dump(gt_keys_info, f, indent=2)
                    print(f"  Generated gt_keys.json ({len(keys)} keys: {keys})")
                break

    metrics_src = os.path.join(task_dir, "evaluation", "metrics.json")
    metrics_dst = os.path.join(data_dst, "metrics.json")
    if os.path.isfile(metrics_src) and not os.path.exists(metrics_dst):
        shutil.copy2(metrics_src, metrics_dst)
        print("  Copied evaluation/metrics.json -> data/metrics.json")

    meta_path = os.path.join(data_dst, "meta_data.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_data = json.load(f)

    for fname in sorted(os.listdir(data_dst)):
        fpath = os.path.join(data_dst, fname)
        if fname.endswith(".npz") and os.path.isfile(fpath):
            try:
                npz = np.load(fpath)
                file_info = {}
                for k in npz.keys():
                    arr = npz[k]
                    file_info[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                data_info[fname] = file_info
            except Exception:
                pass

    if data_info:
        info_path = os.path.join(data_dst, "data_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(data_info, f, indent=2)
        print("  Generated data/data_info.json")

    return meta_data


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)
