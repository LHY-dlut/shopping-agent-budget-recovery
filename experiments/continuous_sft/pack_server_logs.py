"""Archive small evidence from this session. It excludes checkpoints and credentials."""
from pathlib import Path
import subprocess
import tarfile
import datetime
import hashlib

root=Path.cwd()
files=[root/n for n in ("environment.json","code-data.sha256","session.sh","package_arm.py","stop_service.py",
                         "data/manifest.json","device.csv","late-standard-process-memory.csv",
                         "preflight-attempt-01/driver.log","preflight-attempt-01/train-merge.exit")]
for arm in ("standard","focused","prompted_base"):
    folder=root/arm
    files.extend(p for p in folder.glob("*") if p.is_file() and p.suffix in {".log",".json",".txt",".sha256",".exit",".csv"})
    files.extend(p for p in (folder/"primary-service").glob("*") if p.is_file() and p.suffix in {".log",".txt"})
    files.extend(p for p in root.glob(arm+".*.log") if p.is_file())
stamp=datetime.datetime.now().astimezone().isoformat()
proof=root/"compute-at-collection.txt"
proof.write_text(stamp+"\n"+subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory,process_name","--format=csv"],text=True))
files.append(proof)
if (root/"prompted_base/stop.log").is_file():files.append(root/"prompted_base/stop.log")
archive=root/"execution-evidence.tar.gz"
with tarfile.open(archive.with_suffix(".partial"),"w:gz") as tar:
    for f in sorted(set(files)):tar.add(f,arcname=f.relative_to(root).as_posix(),recursive=False)
archive.with_suffix(".partial").replace(archive)
with archive.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
archive.with_suffix(archive.suffix+".sha256").write_text(digest+"  "+archive.name+"\n")
print(stamp,len(set(files)),digest,flush=True)
