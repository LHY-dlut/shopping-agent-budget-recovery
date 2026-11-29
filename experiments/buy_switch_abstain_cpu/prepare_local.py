"""Prepare an isolated local copy and search index for the embedded simulator."""
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path
from sources import CATALOG, ENV, HERE, file_hash, read_json

CACHE = HERE / ".cache"
PRODUCTS = CACHE / "products.json"
INDEX = CACHE / "products.sqlite3"

def prepare():
    CACHE.mkdir(exist_ok=True)
    marker = CACHE / "source.sha256"
    source_hash = file_hash(CATALOG)
    if not PRODUCTS.exists() or not marker.exists() or marker.read_text() != source_hash:
        tmp = PRODUCTS.with_suffix(".partial")
        with gzip.open(CATALOG, "rb") as src, tmp.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        tmp.replace(PRODUCTS)
        marker.write_text(source_hash)
    manifest = INDEX.with_suffix(".manifest.json")
    if not INDEX.exists() or not manifest.exists() or read_json(manifest)["product_data_sha256"] != file_hash(PRODUCTS):
        subprocess.run([sys.executable, str(ENV/"scripts/build_index.py"), "--products", str(PRODUCTS), "--output", str(INDEX)], check=True)
    return read_json(manifest)

if __name__ == "__main__":
    print(prepare())
