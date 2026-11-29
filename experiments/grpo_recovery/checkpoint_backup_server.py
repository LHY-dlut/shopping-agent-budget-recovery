"""No-card manifest/release stages. All commands default to planning only."""
import argparse
import glob
import json
import os
from pathlib import Path
import sys

from full_checkpoint import read,save,sha,make_manifest,validate_ticket,release_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('manifest','release'))
    parser.add_argument('--project',type=Path,default=Path('/root/autodl-tmp/shopping-agent'))
    parser.add_argument('--bundle',type=Path,default=Path('/root/autodl-tmp/grpo-recovery-quota-v7'))
    parser.add_argument('--ticket',type=Path);parser.add_argument('--manifest',type=Path)
    parser.add_argument('--ack',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    if not a.execute:
        print(json.dumps({'status':'PLANNED','action':a.action,'checkpoint_bytes_read':'NOT_RUN',
                          'source_deletion':'NOT_RUN','model_load':'NOT_RUN','training':'NOT_RUN'}));return
    if os.name!='posix' or glob.glob('/dev/nvidia*'):raise ValueError('full backup/release work is no-card only')
    if sha(a.bundle/'plan.json')!='c8dbf7a90533f7e52bbd59f355ea8efadb8e4da37ae9de42f482e0b36ebb72df':
        raise ValueError('wrong deployed quota-v7 source plan')
    sys.path.insert(0,str(a.bundle.resolve()))
    if a.action=='manifest':
        if not a.ticket:parser.error('--ticket required')
        if a.output.exists():raise ValueError('preserve existing manifest; use a fresh output')
        result=make_manifest(a.project,a.ticket);save(a.output,result)
    else:
        if not a.manifest or not a.ack:parser.error('release requires exact manifest and verified-local acknowledgment')
        manifest=read(a.manifest)
        result=release_source(a.project,manifest,read(a.ack),a.output,execute=True)
        from space_plan import plan
        result['space_after_release']=plan(result['disk_after']['free'],checkpoint=manifest['total_allocated_bytes'])
        save(a.output/'release-receipt.json',result)
    print(json.dumps({'status':result['status'],'run_id':result['run_id'],'training':'NOT_RUN'},indent=2))


if __name__=='__main__':main()
