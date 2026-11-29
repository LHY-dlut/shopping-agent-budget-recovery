"""In-process native ShopSimulator. Only public observations are returned to rules."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from uuid import uuid4

from prepare_local import PRODUCTS, INDEX, prepare
from sources import ENV
from shopping_grpo.environment.tools import tool_call_to_action
from web_agent_site.envs.web_agent_text_env import SimServer, WebAgentTextEnv
from web_agent_site.engine.reward_features import canonicalize_option_axis, normalize_option_text

def key(asin, options):
    return json.dumps([str(asin), sorted((canonicalize_option_axis(k),normalize_option_text(v))
                                         for k,v in options.items())],ensure_ascii=False,separators=(",",":"))

def start_server():
    manifest = prepare()
    os.environ["SHOP_SEARCH_INDEX"] = str(INDEX)
    os.environ["SHOP_ENV_CONFIG"] = str(ENV/"configs/environment.json")
    server = SimServer("http://127.0.0.1:3000",str(PRODUCTS))
    assert len(server.product_item_dict) == manifest["product_count"] == 23421
    return server,manifest

class Session:
    def __init__(self, env):
        self.env = env
        self.obs = env.structured_observation()
        self.trace = []
        self.terminal = None

    def call(self, name, args=None):
        args = args or {}
        if self.terminal is not None or len(self.trace) >= 35:
            raise RuntimeError("episode ended or exceeded the common 35-action budget")
        action = tool_call_to_action(name,args)
        if name == "search_products":
            if not self.obs["search_available"] or args["query"].startswith("<"):
                raise ValueError(f"illegal public search: {args}")
        elif name != "finish_without_purchase":
            if not action.startswith("click[") or action[6:-1].lower() not in [str(v).lower() for v in self.obs["actions"]]:
                raise ValueError(f"illegal public action {action} on {self.obs['page_type']}")
        before = self.obs
        _,status,_ = self.env.step(action)
        if status.get("done"):
            purchase = status.get("purchase") or {}
            self.terminal = {"tool":name,"reason":status.get("termination_reason"),
                             "native_outcome":status.get("reward_detail",{}).get("reward_type"),
                             "asin":purchase.get("asin"),"options":purchase.get("options"),
                             "price":before.get("selected_price") if purchase else None}
            self.obs = {"page_type":"terminal","actions":[],"done":True}
        else:
            self.obs = self.env.structured_observation()
        self.trace.append({"tool":name,"args":deepcopy(args),"observation":deepcopy(self.obs)})
        return deepcopy(self.obs)

@contextmanager
def episode(server,goal):
    # A temporary goal entry lets the unmodified engine run the edited text and budget.
    idx=len(server.goals); server.goals.append(deepcopy(goal))
    name=uuid4().hex
    try:
        env=WebAgentTextEnv(observation_mode="text",server=server)
        env.reset(idx=idx,session=name)
        yield Session(env)
    finally:
        server.user_sessions.pop(name,None)
        server.goals.pop()

def teacher_replay(server,tid,row):
    with episode(server,server.goals[tid]) as s:
        for msg in row["messages"]:
            for tc in msg.get("tool_calls",[]):
                f=tc["function"]; args=f["arguments"]
                if f["name"]=="think": continue
                s.call(f["name"],json.loads(args) if isinstance(args,str) else args)
        return s.terminal,s.trace

def witness(server,goal,offer):
    """Privileged evidence only. Even this verifier must use legally returned action targets."""
    product=server.product_item_dict[offer["asin"]]
    with episode(server,goal) as s:
        obs=s.call("search_products",{"query":product["title"]})
        for _ in range(8):
            if offer["asin"] in obs["actions"]: break
            if "next >" not in [a.lower() for a in obs["actions"]]: return None
            obs=s.call("next_page")
        if offer["asin"] not in obs["actions"]: return None
        obs=s.call("open_product",{"asin":offer["asin"]})
        for axis,value in offer["options"].items():
            values=next((vs for k,vs in obs.get("available_options",{}).items()
                         if canonicalize_option_axis(k)==canonicalize_option_axis(axis)),[])
            choices=[v for v in values if normalize_option_text(v)==normalize_option_text(value)]
            if len(choices)!=1: return None
            obs=s.call("select_option",{"value":choices[0]})
        if obs.get("selected_price")!=offer["price"] or key(offer["asin"],obs.get("selected_options",{}))!=key(offer["asin"],offer["options"]):
            return None
        s.call("buy_now")
        if not s.terminal["asin"] or key(s.terminal["asin"],s.terminal["options"])!=key(offer["asin"],offer["options"]): return None
        return {"actions":[[t["tool"],t["args"]] for t in s.trace],"terminal":s.terminal}
