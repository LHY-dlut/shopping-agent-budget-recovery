"""Copy a completed run archive over SSH and verify its SHA256 before use."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent


def fetch(server, port, session, arm, kind):
    if not re.fullmatch(r"[a-zA-Z0-9.-]+",server) or not re.fullmatch(r"[a-zA-Z0-9_-]+",session):
        raise ValueError("invalid SSH endpoint or session")
    dest=HERE/"checks"/session/arm
    dest.mkdir(parents=True,exist_ok=True)
    filename=f"{arm}.{kind}.tar.gz"
    remote=f"/root/autodl-tmp/shopping-agent/outputs/pilots/{session}/{filename}"
    options=["scp","-q","-i",str(Path.home()/".ssh/id_rsa_autodl_shopping"),"-P",str(port),
             "-o","BatchMode=yes","-o","IdentitiesOnly=yes","-o","ConnectTimeout=8","-o","StrictHostKeyChecking=yes"]
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        temp=Path(scratch)
        subprocess.run([*options,f"root@{server}:{remote}",f"root@{server}:{remote}.sha256",str(temp)],
                       check=True,timeout=300 if kind=="adapter" else 35)
        expected=(temp/(filename+".sha256")).read_text().split()
        with (temp/filename).open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if expected!=[digest,filename]:
            raise ValueError("archive integrity check failed")
        if kind=="receipt":
            with tarfile.open(temp/filename) as arc:
                allowed={"weights.sha256","hardware.csv","train.log","merge.log","train-start.txt","train-end.txt",
                         "merge-end.txt","train-merge.exit","initial-tensors.sha256","train_summary.json","merge_manifest.json",
                         "driver.log","adapter_config.json"}
                if {a.name for a in arc}!=allowed or any(not a.isfile() for a in arc):
                    raise ValueError("unexpected receipt contents")
                arc.extractall(dest,filter="data")
        os.replace(temp/filename,dest/filename)
        os.replace(temp/(filename+".sha256"),dest/(filename+".sha256"))
    print(arm,kind,digest,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("receipt","adapter"))
    p.add_argument("--arm",choices=("standard","focused"),required=True)
    p.add_argument("--session",required=True);p.add_argument("--host",required=True);p.add_argument("--port",type=int,required=True)
    args=p.parse_args()
    fetch(args.host,args.port,args.session,args.arm,args.kind)
