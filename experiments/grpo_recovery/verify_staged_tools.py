"""Verify the small staged-tools payload and optional deployed parent, without engines."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(folder,parent=None):
    folder=Path(folder).resolve();manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,value in manifest['files'].items():
        path=folder/name
        if path.resolve()!=path or not path.resolve().is_relative_to(folder):raise ValueError('unsafe tools member')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=value:raise ValueError('staged tools checksum differs: '+name)
    if parent is not None:
        parent=Path(parent).resolve()
        digest=hashlib.sha256((parent/'plan.json').read_bytes()).hexdigest()
        ready=json.loads((parent/'cpu-ready.json').read_text())
        if digest!=manifest['parent_plan_sha256'] or ready['plan_sha256']!=digest:raise ValueError('wrong/stale deployed parent')
    return {'status':'STAGED_TOOLS_FILES_VERIFIED','files':len(manifest['files']),
            'parent_checked':parent is not None,'training':'NOT_RUN','model_load':'NOT_RUN'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--tools',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--parent',type=Path);a=p.parse_args();print(json.dumps(verify(a.tools,a.parent),indent=2))
