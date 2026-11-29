"""Prepare only the isolated simulator in no-card mode, then use the main Python for GRPO checks."""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PINS = {
    "beautifulsoup4": "4.11.1", "click": "8.5.1", "cloudpickle": "3.1.3", "colorama": "0.4.6",
    "commonmark": "0.9.2", "flask": "2.1.2", "gym": "0.24.0", "gym-notices": "0.1.0",
    "itsdangerous": "2.2.0", "jinja2": "3.1.6", "markupsafe": "3.0.4", "numpy": "1.26.4",
    "pygments": "2.21.0", "rich": "12.4.4", "soupsieve": "4.1.2", "tqdm": "4.64.0", "werkzeug": "2.1.2",
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_requirements(path):
    parsed = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, value = line.split("==")
        key = name.lower()
        if key in parsed:
            raise ValueError("duplicate CPU dependency")
        parsed[key] = value
    if parsed != PINS:
        raise ValueError("CPU requirement list differs from accepted local simulator environment")


def plan(project, bundle, requirements, uv):
    project, bundle = Path(project).resolve(), Path(bundle).resolve()
    validate_requirements(requirements)
    cpu = project / "environments/ShopSimulator/.venv-shopsim"
    main = project / ".venv/bin/python"
    return {"status": "PLANNED", "project": str(project), "bundle": str(bundle),
            "main_python": str(main), "cpu_environment": str(cpu), "requirements": str(requirements),
            "requirements_sha256": sha(requirements), "pins": PINS,
            "create": [str(uv), "venv", "--python", str(main), "--no-python-downloads", str(cpu)],
            "install": [str(uv), "pip", "install", "--python", str(cpu / "bin/python"), "--no-deps", "--index-url",
                        "https://pypi.tuna.tsinghua.edu.cn/simple", "-r", str(requirements)],
            "check": [str(uv), "pip", "check", "--python", str(cpu / "bin/python")],
            "prepare": [str(main), str(bundle / "launch.py"), "cpu", "--project", str(project),
                        "--environment-python", str(cpu / "bin/python")],
            "gpu_training": "NOT_RUN"}


def ensure_no_card():
    if not sys.platform.startswith("linux"):
        raise ValueError("CPU server preparation requires Linux no-card mode")
    if glob.glob("/dev/nvidia[0-9]*"):
        raise ValueError("GPU allocation detected; switch to no-card mode before preparing CPU dependencies")


def check_protected(project, manifest):
    for name, expected in manifest["protected_config"].items():
        if name not in {"pyproject.toml", "uv.lock"} or sha(project / name) != expected:
            raise ValueError("server dependency configuration differs; preserve and audit: " + name)


def metadata(python):
    code = "import json,importlib.metadata as m;print(json.dumps({str(d.metadata.get('Name','')).lower():d.version for d in m.distributions()}))"
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    result = subprocess.run([str(python), "-c", code], env=env, capture_output=True, text=True, timeout=30, check=True)
    return json.loads(result.stdout)


def execute(spec):
    # Resource gate runs before environment creation or network access.
    ensure_no_card()
    project, bundle, cpu = Path(spec["project"]), Path(spec["bundle"]), Path(spec["cpu_environment"])
    manifest = read(bundle / "plan.json")
    check_protected(project, manifest)
    if not Path(spec["main_python"]).is_file():
        raise ValueError("existing main environment is missing; this entry never recreates it")
    if cpu.exists() and not (cpu / "bin/python").is_file():
        raise ValueError("partial simulator environment exists; inspect it without overwriting")
    control_spec = importlib.util.spec_from_file_location("cpu_run_control", project / "scripts/run_control.py")
    runs = importlib.util.module_from_spec(control_spec)
    control_spec.loader.exec_module(runs)
    record = runs.RunRecord(stage="simulator-cpu-bootstrap", output_root=project / "outputs/grpo-preparation",
                            validation_level="CPU_ONLY", config=spec)
    record.transition("RUNNING")
    before = metadata(spec["main_python"])
    environment = dict({k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}},
                       UV_PYTHON_DOWNLOADS="never", UV_CACHE_DIR=str(project.parent / "cache/uv"),
                       TMPDIR=str(project.parent / "tmp"), UV_CONCURRENT_DOWNLOADS="1", UV_CONCURRENT_BUILDS="1",
                       UV_CONCURRENT_INSTALLS="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    Path(environment["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    try:
        marker = cpu / ".shopping-grpo-cpu-bootstrap.json"
        owned = {"requirements_sha256": spec["requirements_sha256"], "cpu_environment": str(cpu),
                 "main_environment": str(project / ".venv")}
        install_needed = False
        if cpu.exists():
            actual = metadata(cpu / "bin/python")
            if any(actual.get(name) != version for name, version in PINS.items()):
                if (not marker.is_file() or read(marker) != owned
                        or any(name in actual and actual[name] != version for name, version in PINS.items())):
                    raise ValueError("existing simulator dependencies differ; no package will be overwritten")
                install_needed = True
        else:
            record.run(spec["create"], env=environment, timeout_seconds=60, name="cpu-venv")
            marker.write_text(json.dumps(owned, indent=2) + "\n", encoding="utf-8")
            install_needed = True
        if install_needed:
            record.run(spec["install"], env=environment, timeout_seconds=900, name="cpu-only-packages")
        record.run(spec["check"], env=environment, timeout_seconds=60, name="cpu-pip-check")
        actual = metadata(cpu / "bin/python")
        if any(actual.get(name) != version for name, version in PINS.items()):
            raise ValueError("CPU dependency versions differ after installation")
        if metadata(spec["main_python"]) != before:
            raise ValueError("main environment metadata changed unexpectedly")
        check_protected(project, manifest)
        # Calling launch.py through the main .venv avoids the base interpreter's
        # missing pyarrow while the environment API uses its isolated Python.
        record.run(spec["prepare"], env=environment, timeout_seconds=1200, name="native-data-config-checks")
        check_protected(project, manifest)
        if metadata(spec["main_python"]) != before:
            raise ValueError("main environment metadata changed during preparation")
        record.transition("SUCCEEDED")
        print(json.dumps({"status": "CPU_PREPARATION_COMPLETED", "record": str(record.directory),
                          "main_environment": "UNCHANGED", "gpu_training": "NOT_RUN"}))
    except BaseException as exc:
        if record.data["status"] in {"PLANNED", "RUNNING"}:
            record.transition("FAILED", failure=repr(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--uv", default=shutil.which("uv") or str(Path(sys.base_prefix) / "bin/uv"))
    parser.add_argument("--requirements", type=Path, default=HERE / "cpu-requirements.txt")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    spec = plan(args.project, args.bundle, args.requirements.resolve(), args.uv)
    print(json.dumps(spec, ensure_ascii=False, indent=2))
    if args.execute:
        execute(spec)


if __name__ == "__main__":
    main()
