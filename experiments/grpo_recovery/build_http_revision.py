"""Revise only the deployment launcher after the real no-card HTTP import-path failure."""
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from launch import verify_payload

HERE = Path(__file__).resolve().parent
NAME = "grpo-recovery-http-v2"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    base, dest = HERE / "ready", HERE / "ready-http-v2"
    if dest.exists():
        raise FileExistsError("preserve the existing revision")
    original = read(base / "plan.json")
    verify_payload(base, original)
    dest.mkdir()
    for name in original["files"]:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / name, target)
    shutil.copyfile(HERE / "launch.py", dest / "launch.py")
    note = ("# Deployment revision: CPU HTTP module path and Linux port lifecycle\n\n"
            "This revision includes the ShopSimulator module root in the environment service's PYTHONPATH. "
            "The omissions were found by real Linux no-card HTTP startup and cleanup tests. "
            "The service manager also matches Linux HTTP TIME_WAIT rebind semantics, preserving active-listener rejection. "
            "Model/data/dependencies are unchanged. "
            "CPU and HTTP acceptance must be rerun for this deployment. No GPU training has run.\n\n")
    text = (base / "README.md").read_text(encoding="utf-8").replace("grpo-recovery-v1", NAME)
    (dest / "README.md").write_text(note + text, encoding="utf-8", newline="\n")
    plan = dict(original)
    plan.update(deployment_revision="http-module-root-port-v2", parent_archive_sha256=sha(base / "grpo-recovery-v1.tar.gz"))
    plan["updates"] = dict(original["updates"])
    rel = "scripts/service_control.py"
    repo = HERE.parents[1] / "upstream"
    before = hashlib.sha256(subprocess.check_output(["git", "-C", str(repo), "show", "HEAD:" + rel])).hexdigest()
    if before != "caa3ff8d76559949fb6c40bc26bd47d811f51c588b02e45941678823960e9dc2":
        raise ValueError("service manager differs from reviewed server source")
    target = dest / "patches" / rel
    shutil.copyfile(repo / rel, target)
    plan["updates"][rel] = {"before": before, "after": sha(target)}
    plan["files"] = {name: sha(dest / name) for name in [*original["files"], "patches/" + rel]}
    if any(plan["updates"][n] != v for n, v in original["updates"].items()) or sha(dest / "data/manifest.json") != sha(base / "data/manifest.json"):
        raise ValueError("unexpected model/data/source change")
    (dest / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    verify_payload(dest, plan)
    archive = dest / (NAME + ".tar.gz")
    names = [*plan["files"], "plan.json"]
    with archive.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        for name in sorted(names):
            p = dest / name
            info = tarfile.TarInfo(NAME + "/" + name)
            info.mode, info.size = 0o644, p.stat().st_size
            with p.open("rb") as source:
                tar.addfile(info, source)
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {NAME + "/" + n for n in names}
        for n in names:
            assert hashlib.sha256(tar.extractfile(NAME + "/" + n).read()).hexdigest() == sha(dest / n)
    archive.with_suffix(".gz.sha256").write_text(sha(archive) + "  " + archive.name + "\n", encoding="utf-8", newline="\n")
    result = {"status": "REVISION_VERIFIED", "archive_sha256": sha(archive), "bytes": archive.stat().st_size,
              "members": len(names), "model_data": "UNCHANGED", "service_manager": "PORT_REUSE_FIX", "parent_sha256": plan["parent_archive_sha256"],
              "cpu_execution": "NOT_RUN", "gpu": "NOT_RUN"}
    (dest / "bundle-check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
