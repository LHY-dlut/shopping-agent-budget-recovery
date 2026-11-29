"""把一条 veRL trajectory 绑定到一个 ShopSimulator 环境租约。

session 负责异步训练框架与同步 HTTP 客户端之间的边界：在线程中执行网络调用，
在 coroutine-local context 中暴露当前环境和运行状态，并在任何退出路径释放租约。
"""

from __future__ import annotations

import asyncio

from shopping_grpo.environment.client import ShopAgentEnv
from shopping_grpo.environment.observation import render_observation
from shopping_grpo.environment.approved_tasks import validate_contract
from shopping_grpo.training.grpo.adapter.runtime import current_environment, current_runtime_state, make_runtime_state
from shopping_grpo.training.grpo.trace import canonical_purchase_target


async def environment_call(function, *args):
    """Wait for an in-flight synchronous request before releasing its lease on cancellation."""
    pending = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        # The cancelled coroutine still owns this request and its environment.
        await asyncio.gather(pending, return_exceptions=True)
        raise


class ShopSimulatorSession:
    """负责 reset、绑定 coroutine-local 状态，并保证 release。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:5700",
        timeout: int = 60,
        max_steps: int = 35,
        required_environment_version: str | None = None,
        env_factory=None,
        observation_format="text",
        expected_registry_sha256=None,
    ):
        self.base_url = base_url
        self.timeout = int(timeout)
        self.max_steps = int(max_steps)
        self.required_environment_version = required_environment_version
        self.observation_format = observation_format
        self.expected_registry_sha256 = expected_registry_sha256
        self.env_factory = env_factory or ShopAgentEnv
        self.env = None
        self.state = None
        self.trace_target = None
        self._environment_token = None
        self._state_token = None

    async def start(self, task_id: int) -> dict:
        """启动一条 trajectory，并把首个 observation 放进运行状态。"""
        if self.env is not None:
            raise RuntimeError("ShopSimulator session has already started")
        self.env = self.env_factory(base_url=self.base_url, timeout=self.timeout)
        self.env.include_trace_target = True
        try:
            # ShopAgentEnv 使用阻塞 urllib；放到线程中不会阻塞 veRL 的事件循环。
            initial = await environment_call(self.env.reset, int(task_id))
            self._accept_initial(initial, task_id)
        except BaseException:
            try:
                await environment_call(self.env.release)
            finally:
                self.env = None
            raise

        # ContextVar keeps all private reward/evidence state trajectory-local.
        self._environment_token = current_environment.set(self.env)
        self._state_token = current_runtime_state.set(self.state)
        return self.state

    def _accept_initial(self, initial, task_id):
        self.state = make_runtime_state(task_id=task_id, max_steps=self.max_steps)
        self.state["observation_format"] = self.observation_format
        self.state["public_instruction"] = str(initial.get("instruction", ""))
        if self.observation_format == "json":
            self.state["public_instruction"] = self.state["public_instruction"].removeprefix("Instruction: ").strip()
        if self.expected_registry_sha256 is not None:
            if initial.get("task_registry_sha256") != self.expected_registry_sha256:
                raise ValueError("environment task registry differs from planned registry")
        if initial.get("task_contract") is not None:
            contract = validate_contract(initial["task_contract"], self.expected_registry_sha256)
            if contract["task_id"] != int(task_id):
                raise ValueError("environment reset returned a different approved task")
            self.state["task_contract"] = contract
        if isinstance(initial, dict) and initial.get("_trace_target") is not None:
            private_target = initial["_trace_target"]
            if not isinstance(private_target, dict):
                raise ValueError("ShopSimulator _trace_target must be an object")
            self.trace_target = canonical_purchase_target(
                private_target.get("asin"), private_target.get("options")
            )
        actual_version = (
            initial.get("environment_version") if isinstance(initial, dict) else None
        )
        if (
            self.required_environment_version is not None
            and actual_version != self.required_environment_version
        ):
            raise RuntimeError(
                "ShopSimulator environment version mismatch: "
                f"expected {self.required_environment_version!r}, got {actual_version!r}"
            )
        if isinstance(initial, dict) and initial.get("observation_state") is not None:
            self.state["latest_observation"] = render_observation(
                initial["observation_state"], self.observation_format
            )
            self.state["environment_version"] = actual_version
        else:
            self.state["latest_observation"] = str(
                initial.get("instruction", initial.get("observation", ""))
                if isinstance(initial, dict)
                else initial
            )
        if self.observation_format == "json" and initial.get("observation_state") is None:
            raise ValueError("JSON observation requires structured state at reset")

    async def close(self) -> None:
        """释放环境并恢复 ContextVar；释放失败仍会清理本地绑定。"""
        if self.env is None:
            return
        try:
            await environment_call(self.env.release)
        except Exception as exc:
            if self.state is not None:
                self.state["error"] = f"release_error:{exc.__class__.__name__}:{exc}"
            raise
        finally:
            if self._state_token is not None:
                current_runtime_state.reset(self._state_token)
            if self._environment_token is not None:
                current_environment.reset(self._environment_token)
            self.env = None
            self._state_token = None
            self._environment_token = None
