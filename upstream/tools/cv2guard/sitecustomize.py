"""cv2 import guard for the GPU diagnostic session. Nothing inside the venv is modified.

Activate (prepend the guard directory to PYTHONPATH so `site` imports it):
    export PYTHONPATH=$PWD/tools/cv2guard${PYTHONPATH:+:$PYTHONPATH}
    export CV2_GUARD_LOG=$PWD/outputs/diagnostics/<run_id>/cv2_guard.log
Disable for one process tree:  export CV2_GUARD=0
Disable completely:            remove the directory from PYTHONPATH

Design notes:
- Every Python process started with this PYTHONPATH (including subprocesses that inherit
  the environment) appends one status line: `ACTIVE`, or `DISABLED` when CV2_GUARD=0.
  This distinguishes "guard never loaded" from "cv2 never imported".
- `import cv2` / `import cv2.*` is logged with a stack trace and then fails with
  ModuleNotFoundError (an ImportError subclass), so code that guards the import with
  try/except ImportError degrades exactly as if OpenCV were absent, while code that truly
  needs cv2 crashes loudly with a visible stack.
- find_spec() returns a spec without raising, so availability probes such as
  importlib.util.find_spec("cv2") keep their normal meaning; the failure happens in
  exec_module.
- The guard directory shadows any distro/venv sitecustomize because PYTHONPATH precedes
  site-packages on sys.path. That is intentional for this diagnostic only.
- Log contention: lines are short and appended with O_APPEND; concurrent processes are
  acceptable for an audit log.
"""
import importlib.abc
import importlib.util
import os
import sys
import time
import traceback

GUARD_VERSION = "cv2guard-2026-10-30"
_LOG = os.environ.get("CV2_GUARD_LOG", "/root/autodl-tmp/cv2_guard.log")


def _write(lines):
    try:
        with open(_LOG, "a", encoding="utf-8") as handle:
            handle.write("".join(lines))
            handle.flush()
    except OSError:
        pass


class _FailLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        _write([
            f"--- BLOCKED t={time.time():.3f} pid={os.getpid()} import {module.__name__}\n",
            "".join(traceback.format_stack(limit=20)),
        ])
        raise ModuleNotFoundError(f"{module.__name__} blocked by cv2 guard", name=module.__name__)


class _Cv2Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "cv2" or name.startswith("cv2."):
            return importlib.util.spec_from_loader(name, _FailLoader())
        return None


def _status_line(state):
    return (f"{state} t={time.time():.3f} pid={os.getpid()} ppid={os.getppid()} "
            f"guard={GUARD_VERSION} exe={sys.executable} argv={sys.argv[:3]!r} "
            f"cwd={os.getcwd()!r}\n")


if os.environ.get("CV2_GUARD", "1") == "1":
    sys.meta_path.insert(0, _Cv2Finder())
    _write([_status_line("ACTIVE")])
else:
    _write([_status_line("DISABLED")])
