"""Package only train inputs and an offline-plannable launcher for a future cloned instance."""
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import sys

from gpu_pilot import commands, sha

HERE=Path(__file__).resolve().parent
PROJECT=Path("/root/autodl-tmp/shopping-agent")
REMOTE_BUNDLE=Path("/root/autodl-tmp/budget-recovery-v1")


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")


def main():
    dest=HERE/"ready"
    if dest.exists():raise FileExistsError(dest)
    data=HERE/"data"; manifest=json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    plan={k:manifest[k] for k in ("parent_merged","parent_weight_sha256","parent_adapter_sha256","parent_revision","limit",
                                  "optimizer_steps","seed","batch_size","gradient_accumulation","arms")}
    plan["files"]={arm+".jsonl":manifest["files"][arm+".jsonl"] for arm in ("control","paired")}
    if any(sha(data/n)!=h for n,h in plan["files"].items()):raise ValueError("training file changed")
    plan["manifest_sha256"]=sha(data/"manifest.json")
    prev=HERE.parent/"continuous_sft/checks/a98-20261120-1935/execution-evidence.tar.gz"
    if sha(prev)!="a4434a28a95461d187a58d526e6ee4e4710b1b60248603f08314300ee6852081":raise ValueError("A98 provenance changed")
    with tarfile.open(prev) as arc:
        env=json.load(arc.extractfile("environment.json"))
        plan["template_sha256"]=json.load(arc.extractfile("standard/effective-tokenizer.json"))["templates"][1]
    plan["protected"]={line.split()[1].removeprefix("../../../"):line.split()[0]
                       for line in (env["protected_files"]+"\n"+env["entrypoints"]).splitlines()}
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        out=Path(temp)/"ready";out.mkdir()
        write(out/"training-plan.json",plan)
        write(out/"dry-run.json",{"status":"PLANNED","commands":[commands(plan,PROJECT,REMOTE_BUNDLE,"recovery-pilot-01",arm,18122)
                                                           for arm in ("parent","control","paired")]})
        archive=out/"budget-recovery-v1.tar.gz"
        # Normalize archive metadata so rebuilding from the same bytes is reproducible.
        contents={n:data/n for n in plan["files"]}
        contents.update({"gpu_pilot.py":HERE/"gpu_pilot.py","training-plan.json":out/"training-plan.json"})
        with archive.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as z,tarfile.open(fileobj=z,mode="w") as tar:
            for n,p in sorted(contents.items()):
                info=tarfile.TarInfo("budget-recovery-v1/"+n);info.mode=0o644;info.size=p.stat().st_size
                with p.open("rb") as f:tar.addfile(info,f)
        with tarfile.open(archive) as tar:
            if set(tar.getnames())!={"budget-recovery-v1/"+n for n in contents}:raise ValueError("unexpected bundle members")
            for n,p in contents.items():
                if hashlib.file_digest(tar.extractfile("budget-recovery-v1/"+n),"sha256").hexdigest()!=sha(p):raise ValueError(n)
        h=sha(archive);out.joinpath(archive.name+".sha256").write_text(h+"  "+archive.name+"\n",encoding="utf-8",newline="\n")
        out.rename(dest)
    print("TRAINING_NOT_RUN",h,archive.name)

if __name__=="__main__":main()
