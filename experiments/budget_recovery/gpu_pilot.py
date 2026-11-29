"""Plan the next pilot offline. Explicit execute commands are for a later AutoDL session."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

ARMS=("parent","control","paired")
SEED_CODE='import sys,runpy; from transformers import set_seed; set_seed(42); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")'


def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))


def save(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def init_hash(path):
    # Hash tensor payloads in name order to ignore safetensors header ordering.
    h=hashlib.sha256()
    with path.open("rb") as f:
        header_size=int.from_bytes(f.read(8),"little")
        header=json.loads(f.read(header_size))
        for k in sorted(set(header)-{"__metadata__"}):
            v=header[k]; lo,hi=v["data_offsets"]
            h.update(json.dumps([k,v["dtype"],v["shape"]],separators=(",",":")).encode())
            f.seek(8+header_size+lo);raw=f.read(hi-lo)
            if len(raw)!=hi-lo:raise ValueError("incomplete initial adapter")
            h.update(raw)
    return h.hexdigest()


def check_receipt(r,arm,manifest,manifest_sha):
    if r.get("schema")!="budget-recovery-model-v1" or arm not in ARMS or r.get("arm")!=arm:
        raise ValueError("wrong model receipt")
    if (r.get("dataset_manifest"),r.get("parent_sha256"),r.get("base_revision"))!=(manifest_sha,manifest["parent_weight_sha256"],manifest["parent_revision"]):
        raise ValueError("model provenance mismatch")
    tag=r.get("run_id","")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",tag) or r.get("alias")!=f"budget-recovery-{tag}-{arm}":
        raise ValueError("model alias mismatch")
    if not re.fullmatch("[0-9a-f]{64}",r.get("weight_sha256","")):raise ValueError("missing weight checksum")
    if arm=="parent":
        if r["weight_sha256"]!=r["parent_sha256"] or r.get("model_path")!=manifest["parent_merged"]:raise ValueError("wrong parent model")
    else:
        if (r.get("train_sha256"),r.get("optimizer_steps"))!=(manifest["files"][arm+".jsonl"],manifest["optimizer_steps"]):
            raise ValueError("wrong training data or steps")
        if not r.get("model_path","").endswith("/outputs/pilots/budget-recovery/"+tag+"/"+arm+"/merged"):
            raise ValueError("wrong trained directory")


def commands(plan,root,bundle,tag,arm,port):
    runroot=root/"outputs/pilots/budget-recovery"/tag;out=runroot/arm
    parent=Path(plan["parent_merged"]);py=(root/".venv/bin/python").as_posix()
    dataset=plan["arms"].get(arm,{})
    train=[py,"-c",SEED_CODE,"scripts/train_lora_sft.py","--model",parent.as_posix(),"--revision",plan["parent_revision"],
           "--train",(bundle/(arm+".jsonl")).as_posix(),"--output",(out/"adapter").as_posix(),
           "--max-length",str(plan["limit"]),"--epochs","1","--per-device-train-batch-size","1","--gradient-accumulation-steps","2",
           "--learning-rate","0.0001","--warmup-ratio","0","--seed","42","--max-steps",str(plan["optimizer_steps"]),
           "--logging-steps","1","--capture-initial-adapter","--skip-validation","--gradient-checkpointing","--attention-implementation","sdpa","--dtype","bf16"]
    merge=[py,"scripts/merge_lora_adapter.py","--base-model",parent.as_posix(),"--revision",plan["parent_revision"],
           "--adapter",(out/"adapter").as_posix(),"--output",(out/"merged").as_posix(),"--bf16"]
    model=parent if arm=="parent" else out/"merged"
    serve=["bash","scripts/serve_model.sh",model.as_posix()]
    return {"arm":arm,"alias":f"budget-recovery-{tag}-{arm}","model_path":model.as_posix(),"train":train if arm!="parent" else None,
            "merge":merge if arm!="parent" else None,"serve":serve,"output":out.as_posix(),"expected_rows":dataset.get("rows"),
            "service_env":{"SERVED_MODEL_NAME":f"budget-recovery-{tag}-{arm}","LLM_PORT":str(port),"LLM_MAX_MODEL_LEN":"40960",
                           "LLM_GPU_MEMORY_UTILIZATION":"0.4","LLM_MAX_NUM_SEQS":"1","LLM_ENFORCE_EAGER":"1","VLLM_USE_FLASHINFER_SAMPLER":"0"}}


def child(cmd,root,env,log,until):
    left=until-time.time()
    if left<=0:raise TimeoutError("session deadline reached")
    with log.open("x",encoding="utf-8") as f:
        proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=proc.wait(timeout=left)
            if code:raise subprocess.CalledProcessError(code,cmd)
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=8)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise


def execute(op,arm,plan,cmd,root,bundle,tag,until):
    if os.name!="posix" or until is None or not time.time()<until<=time.time()+3600:
        raise ValueError("execution requires Linux and an explicit session deadline within 60 minutes")
    out=Path(cmd["output"]);parent=Path(plan["parent_merged"]);guard=Path("/root/autodl-tmp/cv2guard")
    for n,h in plan["protected"].items():
        if sha(root/n)!=h:raise ValueError("server config or entrypoint changed: "+n)
    if not (guard/"sitecustomize.py").is_file() or sha(parent/"model.safetensors")!=plan["parent_weight_sha256"]:
        raise ValueError("expected protected runtime and authentic standard SFT checkpoint")
    previous=read(parent/"merge_manifest.json")
    if previous["source"]["base_revision"]!=plan["parent_revision"] or previous["output"]!=parent.as_posix():raise ValueError("parent merge lineage mismatch")
    if sha(parent/"chat_template.jinja")!=plan["template_sha256"]:raise ValueError("parent tokenizer template changed")
    if subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
        raise RuntimeError("GPU has an active compute process")
    env=dict(os.environ,CV2_GUARD="1",PYTHONPATH=f"{guard}:{root}/src:{root}",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
             UV_OFFLINE="1",TOKENIZERS_PARALLELISM="false",DO_NOT_TRACK="1",VLLM_NO_USAGE_STATS="1",OMP_NUM_THREADS="4",
             HF_HOME="/root/autodl-tmp/cache/huggingface",TMPDIR="/root/autodl-tmp/tmp",PYTHONUNBUFFERED="1")
    receipt={"schema":"budget-recovery-model-v1","arm":arm,"run_id":tag,"alias":cmd["alias"],"model_path":cmd["model_path"],
             "dataset_manifest":plan["manifest_sha256"],"parent_sha256":plan["parent_weight_sha256"],"base_revision":plan["parent_revision"]}
    if op=="fit":
        if arm=="parent":raise ValueError("parent is an existing reference")
        if sha(bundle/(arm+".jsonl"))!=plan["files"][arm+".jsonl"]:raise ValueError("train file mismatch")
        out.mkdir(parents=True,exist_ok=False)
        env["CV2_GUARD_LOG"]=str(out/"cv2-fit.log")
        save(out/"commands.json",cmd)
        child(cmd["train"],root,env,out/"train.log",until)
        s=read(out/"adapter/train_summary.json")
        grads=[float(r["grad_norm"]) for r in s["log_history"] if "grad_norm" in r]
        if s["train_examples"]!=cmd["expected_rows"] or s["trainer_global_step"]!=plan["optimizer_steps"] or len(grads)!=plan["optimizer_steps"] or not all(math.isfinite(v) and v>0 for v in [s["parameter_delta_l2"],*grads]):
            raise ValueError("invalid training coverage or optimizer evidence")
        child(cmd["merge"],root,env,out/"merge.log",until)
        merged=read(out/"merged/merge_manifest.json")
        if merged["source"]["base_model"]!=parent.as_posix() or merged["source"]["adapter"]!=(out/"adapter").as_posix():
            raise ValueError("trained checkpoint lineage mismatch")
        receipt.update(weight_sha256=sha(out/"merged/model.safetensors"),adapter_sha256=sha(out/"adapter/adapter_model.safetensors"),
                       train_sha256=plan["files"][arm+".jsonl"],optimizer_steps=s["trainer_global_step"],
                       initial_tensors=init_hash(out/"adapter/initial_adapter/adapter_model.safetensors"))
        other=out.parent/("paired" if arm=="control" else "control")/"receipt.json"
        if other.is_file() and read(other)["initial_tensors"]!=receipt["initial_tensors"]:raise ValueError("LoRA initializations differ")
        check_receipt(receipt,arm,plan,plan["manifest_sha256"])
        save(out/"receipt.json",receipt)
        return
    if arm=="parent":
        out.mkdir(parents=True,exist_ok=True)
        receipt["weight_sha256"]=plan["parent_weight_sha256"]
        if (out/"receipt.json").exists() and read(out/"receipt.json")!=receipt:raise ValueError("parent receipt mismatch")
        save(out/"receipt.json",receipt)
    receipt=read(out/"receipt.json");check_receipt(receipt,arm,plan,plan["manifest_sha256"])
    if arm!="parent" and sha(Path(receipt["model_path"])/"model.safetensors")!=receipt["weight_sha256"]:raise ValueError("served weights changed")
    env.update(cmd["service_env"])
    env["CV2_GUARD_LOG"]=str(out/"cv2-serve.log")
    child(cmd["serve"],root,env,out/f"service-{time.time_ns()}.log",until)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("op",choices=("plan","fit","serve"),nargs="?",default="plan")
    p.add_argument("--arm",choices=ARMS,default="parent");p.add_argument("--run",default="recovery-pilot-01")
    p.add_argument("--plan-file",type=Path,default=Path(__file__).with_name("training-plan.json"))
    p.add_argument("--project",type=Path,default=Path("/root/autodl-tmp/shopping-agent"))
    p.add_argument("--bundle-dir",type=Path);p.add_argument("--port",type=int,default=18122);p.add_argument("--until",type=int)
    args=p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+",args.run) or not 0<args.port<65536:p.error("invalid run ID or port")
    plan=read(args.plan_file); folder=args.bundle_dir or args.plan_file.resolve().parent
    cmd=commands(plan,args.project,folder,args.run,args.arm,args.port)
    if args.op=="plan":print(json.dumps(dict(status="PLANNED",**cmd),indent=2))
    else:execute(args.op,args.arm,plan,cmd,args.project,folder,args.run,args.until)
