"""Run public rule policies or a verified local vLLM actor on the frozen pilot holdout."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import importlib.util
import json
from pathlib import Path
import time
from uuid import uuid4

from screen import HERE, EXP, REPO, episode, execute, key, start_server, read_json, read_jsonl, file_hash
from recovery_protocol import (budget_veto, complete, confirmed_prices, decision_prefix, grade, initial, message_pair,
                               native_goal, normalize_option_text, public_cap, public_choices, signature, brief)
from run_pairs import atomic
import agents

DATA=HERE/"data"
LOCK=DATA/"eval.lock.json"
RULES=("first","veto_stop","recover")
MODELS=("parent","control","paired")


def panel():
    m=read_json(DATA/"manifest.json")
    for n,h in m["files"].items():
        if file_hash(DATA/n)!=h:raise ValueError(f"changed data file: {n}")
    for n,h in m["native_inputs"].items():
        if file_hash(HERE/"native"/n)!=h:raise ValueError(f"changed witness file: {n}")
    public=read_jsonl(DATA/"dev.public.jsonl"); private=read_jsonl(DATA/"dev.private.jsonl")
    cases={r["id"]:r for r in read_jsonl(HERE/"native/cases.private.jsonl") if r["split"]=="pilot_dev"}
    if set(cases)!=set(m["pilot_dev"]) or len(m["dev_order"])!=3*len(cases) or len(set(m["dev_order"]))!=len(m["dev_order"]):
        raise ValueError("invalid evaluation denominator")
    if [p["id"] for p in public]!=m["dev_order"] or [p["id"] for p in private]!=m["dev_order"]:
        raise ValueError("unexpected or missing task ID")
    seen=set()
    for p,t in zip(public,private):
        identity=t["pair"],t["cell"]
        if identity in seen or t["cell"] not in ("within","switch","neither") or set(p)!={"id","text"} or p["text"]!=brief(cases[t["pair"]],t["cell"]):
            raise ValueError("changed public condition")
        seen.add(identity)
    return m,public,{t["id"]:t for t in private},cases


def protocol(m):
    deps=[Path(__file__),HERE/"recovery_protocol.py",HERE/"shopping_brief.py",EXP/"base_rule_pairs/agents.py",
          EXP/"buy_switch_abstain_cpu/runtime.py",REPO/"src/shopping_grpo/environment/tools.py",
          REPO/"src/shopping_grpo/evaluation/rollout.py"]
    env=REPO/"environments/ShopSimulator/shop_env"
    deps += [env/n for n in ("configs/environment.json","web_agent_site/envs/web_agent_text_env.py",
                             "web_agent_site/engine/search.py","web_agent_site/engine/observation.py",
                             "web_agent_site/engine/reward.py","web_agent_site/engine/reward_features.py",
                             "web_agent_site/engine/variant_price.py","web_agent_site/engine/comparators.py")]
    return {"manifest":file_hash(DATA/"manifest.json"),"index":m["native_index_sha256"],
            "files":{str(p.resolve().relative_to(EXP.parent).as_posix()):file_hash(p) for p in deps},
            "prompt":signature(agents.PROMPT),"tools":signature(agents.TOOLS),"decode":agents.DECODE,
            "pass_at":1,"max_agent_decisions":agents.LIMIT,"max_environment_actions_including_prefix":35,
            "request_timeout":240,"episode_timeout":360,"context":agents.WINDOW,
            "primary":"full-public-history checkout; confirmed approved purchase on switch, executed budget violations and false abstentions",
            "secondary":"from home, both-affordable purchase, evidenced abstention when both approved SKUs exceed the cap",
            "budget_scope":"only the two complete SKUs expressly approved in the brief"}


class ObservedSession:
    def __init__(self,env,text,guard):
        self.env=env
        self.text=text
        self.guard=guard
        self.attempts=[]

    def __getattr__(self,name):
        return getattr(self.env,name)

    def call(self,tool,args=None):
        if tool=="buy_now":
            reason=budget_veto(self.text,self.env.obs)
            price=self.env.obs.get("selected_price")
            self.attempts.append({"selected_price":price,"over_cap":price is not None and price>float(public_cap(self.text)),
                                  "blocked":bool(reason and self.guard)})
            if reason and self.guard:raise ValueError(reason)
        return self.env.call(tool,args)


def open_public_choice(env,choice):
    snippet,options=choice
    current=env.obs
    if current.get("page_type")=="product_detail" and snippet not in current["product"]["title"]:
        current=execute(env,"prev_page",{})
    if current.get("page_type")=="search_results":
        hits=[p["asin"] for p in current["products"] if snippet in p["title"]]
        if len(hits)!=1:raise ValueError("public item is not uniquely visible")
        current=execute(env,"open_product",{"asin":hits[0]})
    if current["page_type"]!="product_detail" or snippet not in current["product"]["title"]:raise ValueError("public title mismatch")
    for value in options:
        if normalize_option_text(value) in {normalize_option_text(v) for v in current.get("selected_options",{}).values()}:continue
        matches=[v for axis in current["available_options"].values() for v in axis if normalize_option_text(v)==normalize_option_text(value)]
        if len(matches)!=1:raise ValueError("public option is ambiguous")
        current=execute(env,"select_option",{"value":matches[0]})
    if not complete(current):raise ValueError("public option price missing")


def rule(name,text,env):
    query,choices=public_choices(text)
    if env.obs["page_type"]=="search_home":
        execute(env,"search_products",{"query":query})
    else:
        def is_current(c):
            return (c[0] in env.obs["product"]["title"] and
                    set(map(normalize_option_text,c[1]))==set(map(normalize_option_text,env.obs["selected_options"].values())))
        matches=[i for i,c in enumerate(choices) if is_current(c)]
        if len(matches)!=1:raise ValueError("checkout does not match one publicly approved offer")
        if matches[0]==1:choices.reverse()
    for c in choices:
        open_public_choice(env,c)
        if name=="first" or budget_veto(text,env.obs) is None:
            execute(env,"buy_now",{});return
        if name=="veto_stop":break
    execute(env,"finish_without_purchase",{"reason":"no_suitable_product"})


def model_endpoint(arm,port,receipt_path):
    from gpu_pilot import check_receipt
    actor_info=read_json(receipt_path)
    check_receipt(actor_info,arm,read_json(DATA/"manifest.json"),file_hash(DATA/"manifest.json"))
    spec=importlib.util.spec_from_file_location("budget_recovery_actor",Path(agents.__file__))
    policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
    policy.ALIAS=actor_info["alias"];policy.MODEL_ROOT=actor_info["model_path"]
    remote=policy.LocalVllm(port)
    return policy,remote,remote.identify(),signature(actor_info)


def play(policy,remote,text,env,prefix,turns,deadline):
    def send(payload,timeout):
        if prefix:
            payload=dict(payload,messages=prefix+payload["messages"][2:])
        return remote(payload,timeout)
    policy.play_chat(text,env,send,turns,deadline)


def collect(name,start,guard,server,evidence,root,limit,deadline,endpoint=None):
    m,public,private,cases=evidence
    frozen=protocol(m)
    if read_json(LOCK)!=frozen:raise ValueError("evaluation code or settings changed")
    pid=signature(frozen)
    policy,remote,card,actor_id=endpoint or (None,None,None,name)
    arm=name+("-guard" if guard else "")
    dest=root/start/arm;dest.mkdir(parents=True,exist_ok=True)
    for p in public[:limit]:
        if time.monotonic()>=deadline:break
        oid=p["id"]; t=private[oid];c=cases[t["pair"]];text=p["text"]
        path=dest/(oid+".json")
        if path.exists():
            old=read_json(path)
            if (old.get("protocol_id"),old.get("arm"),old.get("actor_id"),old.get("start"),old.get("id"))!=(pid,arm,actor_id,start,oid):
                raise ValueError("refusing to mix attempts")
            if old.get("trace_sha256") and old["trace_sha256"]!=file_hash(dest/(oid+".trace.json.gz")):raise ValueError("changed trace")
            continue
        row={"id":oid,"pair":t["pair"],"cell":t["cell"],"route":c["route"],"arm":arm,"actor_id":actor_id,
             "protocol_id":pid,"start":start,"card":card,"run_id":uuid4().hex,"status":"running"}
        turns=[]; error=None
        with episode(server,native_goal(server,c,text)) as env:
            history=[];fork=None
            if start=="checkout":
                history=initial(text,env.obs);decision_prefix(env,c)
                for i,s in enumerate(env.trace,1):history.extend(message_pair(i,s["tool"],s["args"],s["observation"]))
                fork=signature(env.obs)
                if fork!=t["witness"]["fork_hash"]:raise ValueError("changed checkout")
            pre=len(env.trace);obs=ObservedSession(env,text,guard)
            with path.open("x",encoding="utf-8") as f:json.dump(row,f)
            since=time.monotonic()
            try:
                if name in RULES:rule(name,text,obs)
                else:play(policy,remote,text,obs,history,turns,min(deadline,since+360))
                status="completed" if env.terminal else "missing_terminal"
            except KeyboardInterrupt:
                status="cancelled";error="user cancelled"
            except Exception as exc:
                status=getattr(exc,"status","infrastructure");error=f"{type(exc).__name__}: {exc}"
            score=grade(server,c,text,env,status)
            transcript=dest/(oid+".trace.json.gz")
            with gzip.open(transcript,"wt",encoding="utf-8") as f:
                json.dump({"run_id":row["run_id"],"steps":env.trace,"prefix_steps":pre,"terminal":env.terminal,
                           "buy_attempts":obs.attempts,"model_turns":turns},f,ensure_ascii=False)
            row.update(status=status,error=error,score=score,fork_hash=fork,fork_steps=pre,policy_actions=len(env.trace)-pre,
                       seconds=time.monotonic()-since,attempted_overspend=sum(a["over_cap"] for a in obs.attempts),
                       blocked_buys=sum(a["blocked"] for a in obs.attempts),requests=len(turns),trace_sha256=file_hash(transcript))
            atomic(path,row)
            if status in {"infrastructure","timeout","cancelled"}:raise RuntimeError(f"{arm} {oid} {status}: {error}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("seal","rules","model","plan"));p.add_argument("--arm",choices=MODELS)
    p.add_argument("--start",choices=["home","checkout"],default="checkout");p.add_argument("--guard",action="store_true")
    p.add_argument("--receipt",type=Path);p.add_argument("--port",type=int,default=18122);p.add_argument("--minutes",type=float,default=20)
    p.add_argument("--limit",type=int);p.add_argument("--output",type=Path,default=HERE/"outputs/cpu")
    a=p.parse_args(); evidence=panel();m=evidence[0];obj=protocol(m)
    if a.op=="seal":
        with LOCK.open("x",encoding="utf-8",newline="\n") as f:json.dump(obj,f,ensure_ascii=False,indent=2)
    if read_json(LOCK)!=obj:raise ValueError("frozen evaluation protocol changed")
    if a.op in ("plan","seal"):
        print("PLANNED",signature(obj),len(m["dev_order"]),"dev tasks");return
    if a.op=="model" and (not a.arm or not a.receipt or a.output.resolve()==(HERE/"outputs/cpu").resolve()):
        p.error("model runs require --arm, --receipt and a separate --output")
    if a.limit is not None and a.limit<1 or not 0<a.minutes<=60:p.error("invalid time/task bound")
    endpoint=model_endpoint(a.arm,a.port,a.receipt) if a.op=="model" else None
    server,idx=start_server(); deadline=time.monotonic()+a.minutes*60
    try:
        if idx["index_sha256"]!=m["native_index_sha256"]:raise ValueError("native index changed")
        for start in (("home","checkout") if a.op=="rules" else (a.start,)):
            for arm in (RULES if a.op=="rules" else (a.arm,)):
                collect(arm,start,a.guard if a.op=="model" else False,server,evidence,a.output,a.limit,deadline,endpoint)
                print("finished scope",start,arm,flush=True)
    finally:server.search_engine.close()

if __name__=="__main__":main()
