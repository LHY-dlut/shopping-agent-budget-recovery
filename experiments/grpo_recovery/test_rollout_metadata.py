"""Regression from a real mixed-worker batch: missing optional keys lose rows."""
import ast
import asyncio
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_adapter(target):
    parent = ModuleType('verl.experimental.agent_loop.tool_agent_loop')
    from enum import Enum
    parent.AgentState = Enum('AgentState', {'TERMINATED': 'terminated'})
    class Parent:
        def __init__(self,*a,**kw):
            self.max_tool_response_length=65536; self.response_length=8192
        async def run(self,*a,**kw):return SimpleNamespace(extra_fields={},reward_score=None)
    parent.ToolAgentLoop=Parent
    source=ROOT/'upstream/src/shopping_grpo/training/grpo/adapter/agent_loop.py'
    spec=importlib.util.spec_from_file_location('metadata_adapter_fixture',source);module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{parent.__name__:parent}):spec.loader.exec_module(module)
    from shopping_grpo.training.grpo.adapter.runtime import make_runtime_state
    class Session:
        def __init__(self,**kw):self.trace_target=target
        async def start(self,task):
            state=make_runtime_state(task,35);state['done']=True;return state
        async def close(self):pass
    module.ShopSimulatorSession=Session
    module.reward_breakdown=lambda s:{'total':1.0}
    module.apply_reward_length_shaping=lambda b,*a,**kw:b
    module.apply_training_reward_profile=lambda b,*a,**kw:b
    module.terminal_reward=lambda *a,**kw:1.0
    loop=module.ShoppingToolAgentLoop()
    return asyncio.run(loop.run({},extra_info={'task_id':1}))


@pytest.mark.parametrize('target',[None,{'asin':'123456789012','options':{'color':'blue'}}])
def test_actual_adapter_keeps_optional_target_slot_and_reward(target):
    out=run_adapter(target)
    assert 'trace_target' in out.extra_fields and out.extra_fields['trace_target']==target
    assert out.reward_score==1.0 and out.extra_fields['shopping']['task_id']==1


def test_pinned_sdk_concat_reproduces_failure_and_accepts_all_eight_fixed_rows():
    import torch
    # Execute the actual pinned concat and key-collection functions, with a tiny
    # tensor-backed DataProto stand-in. No Ray, vLLM or model is imported.
    protocol=ast.parse((ROOT/'experiments/grpo_recovery/.deps/verl/protocol.py').read_text(encoding='utf-8'))
    method=next(n for c in protocol.body if isinstance(c,ast.ClassDef) and c.name=='DataProto'
                for n in c.body if isinstance(n,ast.FunctionDef) and n.name=='concat')
    method.decorator_list=[]
    util=ast.parse((ROOT/'experiments/grpo_recovery/.deps/verl/utils/py_functional.py').read_text(encoding='utf-8'))
    collect=next(n for n in util.body if isinstance(n,ast.FunctionDef) and n.name=='list_of_dict_to_dict_of_list')
    from collections import defaultdict
    class Proto:
        def __init__(self,batch,non_tensor_batch,meta_info=None):
            self.batch=batch;self.non_tensor_batch=non_tensor_batch;self.meta_info=meta_info or {}
            for key,value in non_tensor_batch.items():assert value.shape[0]==len(batch),f'{key}:lost rows'
    env={'torch':torch,'np':np,'DataProto':Proto,'defaultdict':defaultdict}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[collect,method],type_ignores=[])),'pinned-verl-concat','exec'),env)
    native=Proto(torch.zeros(4,1),{'trace_target':np.array([{'gold':i} for i in range(4)],dtype=object)})
    recovery_missing=Proto(torch.zeros(4,1),{})
    with pytest.raises(AssertionError,match='lost rows'):env['concat']([native,recovery_missing])
    fixed=run_adapter(None)
    recovery=Proto(torch.zeros(4,1),{'trace_target':np.array([fixed.extra_fields['trace_target']]*4,dtype=object)})
    result=env['concat']([native,recovery])
    assert len(result.batch)==8 and result.non_tensor_batch['trace_target'].shape==(8,)
    assert result.non_tensor_batch['trace_target'][:4].tolist()==native.non_tensor_batch['trace_target'].tolist()
    assert result.non_tensor_batch['trace_target'][4:].tolist()==[None]*4
