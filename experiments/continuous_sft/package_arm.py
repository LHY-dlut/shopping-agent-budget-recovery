"""Export portable trained adapters and a small evidence archive, without base weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from safetensors import safe_open


def tensor_fingerprint(path):
    digest = hashlib.sha256()
    with safe_open(path, framework="numpy") as weights:
        for key in sorted(weights.keys()):
            tensor = weights.get_tensor(key)
            digest.update(json.dumps([key, str(tensor.dtype), tensor.shape], separators=(",", ":")).encode())
            digest.update(tensor.tobytes())
    return digest.hexdigest()


def archive(path, files):
    temp = path.with_suffix(path.suffix+".partial")
    with tarfile.open(temp, "w:gz", compresslevel=1) as out:
        for arcname, source in files.items():
            out.add(source, arcname=arcname, recursive=False)
    temp.replace(path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    path.with_suffix(path.suffix+".sha256").write_text(digest+"  "+path.name+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("standard","focused"))
    a = p.parse_args().arm
    root=Path(a)
    if (root/"train-merge.exit").read_text().strip()!="0":
        raise SystemExit("training/merge incomplete")
    adapter=root/"adapter"
    fingerprint=tensor_fingerprint(adapter/"initial_adapter/adapter_model.safetensors")
    (root/"initial-tensors.sha256").write_text(fingerprint+"\n")
    receipt={n:root/n for n in ("weights.sha256","hardware.csv","train.log","merge.log","train-start.txt","train-end.txt","merge-end.txt","train-merge.exit","initial-tensors.sha256")}
    receipt.update({"train_summary.json":adapter/"train_summary.json","merge_manifest.json":root/"merged/merge_manifest.json",
                    "driver.log":Path(a+".driver.log"),"adapter_config.json":adapter/"adapter_config.json"})
    archive(Path(a+".receipt.tar.gz"),receipt)
    archive(Path(a+".adapter.tar.gz"),{k:adapter/k for k in ("adapter_model.safetensors","adapter_config.json")})
    print(a,fingerprint,flush=True)


if __name__=="__main__":
    main()
