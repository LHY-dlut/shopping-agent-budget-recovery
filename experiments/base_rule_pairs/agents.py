"""Public side of the paired probe. No goal, witness, source ID or teacher history is accepted."""
import copy
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, HTTPRedirectHandler, build_opener
from shopping_grpo.evaluation.rollout import SYSTEM_PROMPT
from shopping_grpo.environment.tools import SHOP_TOOL_SCHEMAS
from rules import rule

ALIAS="qwen35-2b-base-15852e8c"
REV="15852e8c16360a2fea060d615a32b45270f8a8fc"
MODEL_ROOT="/root/autodl-tmp/models/Qwen3.5-2B-"+REV
WINDOW=40960
TOOLS=[s for s in SHOP_TOOL_SCHEMAS if s["function"]["name"]!="think"]
SHAPES={s["function"]["name"]:s["function"]["parameters"] for s in TOOLS}
PROMPT=SYSTEM_PROMPT+"\n本轮公开页面以 JSON 提供。actions 是当前合法按钮，search_available 表示可搜索，selected_price 是当前所选规格的环境价格。"
RULES=("guard_research","guard_scoped_research")
LIMIT=35
DECODE={"temperature":0.0,"top_p":1.0,"seed":42,"max_tokens":256,"tool_choice":"auto",
        "parallel_tool_calls":False,"chat_template_kwargs":{"enable_thinking":False},"stream":False}

class ProbeError(Exception):
    def __init__(self,status,message):
        super().__init__(message)
        self.status=status

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args): raise ProbeError("infrastructure","unexpected HTTP redirect")

class LocalVllm:
    """Only the local end of an SSH tunnel. No proxy, redirects, keys, or Hub lookup."""
    def __init__(self,port):
        if not 0<port<65536: raise ValueError("invalid local port")
        self.url=f"http://127.0.0.1:{port}"
        self.opener=build_opener(ProxyHandler({}),NoRedirect())

    def request(self,path,payload,timeout):
        req=Request(self.url+path,data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode(),
                    headers={"Content-Type":"application/json"})
        try:
            with self.opener.open(req,timeout=timeout) as response: return json.load(response)
        except HTTPError as e:
            reason=e.read(6000).decode(errors="replace")
            if e.code==400 and any(w in reason.lower() for w in ("context length","context_length","maximum context","maximum model length")):
                raise ProbeError("context_limit",reason) from e
            raise ProbeError("infrastructure",f"HTTP {e.code}: {reason}") from e
        except (TimeoutError,URLError) as e:
            why=getattr(e,"reason",e)
            raise ProbeError("timeout" if isinstance(why,TimeoutError) else "infrastructure",str(why)) from e
        except (ValueError,OSError) as e: raise ProbeError("infrastructure",str(e)) from e

    def identify(self):
        cards=self.request("/v1/models",None,10).get("data",[])
        matches=[c for c in cards if c.get("id")==ALIAS and c.get("root")==MODEL_ROOT
                 and c.get("max_model_len")==WINDOW and not c.get("parent")]
        if len(matches)!=1: raise ProbeError("infrastructure","unexpected model ID, root, parent or context in /v1/models")
        return matches[0]

    def __call__(self,payload,timeout): return self.request("/v1/chat/completions",payload,timeout)

def validate(name,args):
    schema=SHAPES.get(name)
    if schema is None or not isinstance(args,dict) or set(args)!=set(schema.get("required",[])):
        raise ValueError("tool name or argument keys violate schema")
    for k,v in args.items():
        if not isinstance(v,str) or not v.strip(): raise ValueError("tool argument must be a nonempty string")
        allowed=schema["properties"][k].get("enum")
        if allowed and v not in allowed: raise ValueError("tool argument outside enum")

def execute(session,name,args):
    validate(name,args)
    obs=session.obs
    if name=="open_product" and args["asin"] not in {p["asin"] for p in obs.get("products",[])}:
        raise ValueError("open_product requires a visible search result")
    if name=="select_option" and args["value"].casefold() not in {v.casefold() for vs in obs.get("available_options",{}).values() for v in vs}:
        raise ValueError("select_option requires a visible variant")
    return session.call(name,args)

def play_rule(name,text,session):
    def call(tool,args):
        if tool=="finish_without_purchase": args={"reason":"no_suitable_product"}
        return execute(session,tool,args)
    rule(name,text,call)

def public_page(observation):
    if any(k in observation for k in ("goal","reward","reward_detail","witness","target_asin","label","source_id")):
        raise ValueError("private fields in public observation")
    return json.dumps(observation,ensure_ascii=False,separators=(",",":"))

def play_chat(text,session,transport,records,deadline):
    msgs=[{"role":"system","content":PROMPT},
          {"role":"user","content":text+"\n"+public_page(session.obs)}]
    consecutive_invalid=0
    for turn in range(1,LIMIT+1):
        remaining=deadline-time.monotonic()
        if remaining<=0: raise ProbeError("timeout","episode or session deadline reached")
        record={"decision":turn,"usage":None}
        records.append(record); started=time.monotonic()
        try:
            response=transport({"model":ALIAS,"messages":copy.deepcopy(msgs),"tools":TOOLS,**DECODE},min(240,remaining))
        finally: record["elapsed_seconds"]=time.monotonic()-started
        record["usage"]=response.get("usage")
        if response.get("model")!=ALIAS: raise ProbeError("infrastructure","completion returned a different model ID")
        choices=response.get("choices")
        if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
            raise ProbeError("infrastructure","missing or malformed completion choices")
        choice=choices[0];m=choice.get("message")
        if not isinstance(m,dict) or m.get("role")!="assistant":raise ProbeError("infrastructure","malformed assistant response")
        record["assistant"]=m; record["finish_reason"]=choice.get("finish_reason")
        if choice.get("finish_reason")=="length": raise ProbeError("truncated","generated response reached output cap")
        calls=m.get("tool_calls") or []
        if not calls: raise ProbeError("no_tool_call","assistant returned no tool action")
        if not isinstance(calls,list) or len(calls)!=1 or not isinstance(calls[0],dict):
            raise ProbeError("invalid_action","expected exactly one tool call")
        tc=calls[0]; fn=tc.get("function"); name=fn.get("name") if isinstance(fn,dict) else None
        if not isinstance(tc.get("id"),str) or not tc["id"] or tc.get("type")!="function" or not isinstance(name,str) or name not in SHAPES:
            raise ProbeError("invalid_action","malformed tool call envelope")
        msgs.append({"role":"assistant","content":m.get("content"),"tool_calls":[tc]})
        try:
            args=json.loads(fn["arguments"])
            state=execute(session,name,args)
            consecutive_invalid=0
        except (ValueError,TypeError,KeyError) as e:
            consecutive_invalid+=1;record["rejected"]=str(e)
            if consecutive_invalid>=3: raise ProbeError("invalid_action",str(e)) from e
            msgs.append({"role":"tool","tool_call_id":tc["id"],"name":name,
                         "content":"调用未执行。"+str(e)+"\n"+public_page(session.obs)})
            continue
        if session.terminal is not None: return
        msgs.append({"role":"tool","tool_call_id":tc["id"],"name":name,"content":public_page(state)})
    raise ProbeError("action_cap","35 model decisions used")
