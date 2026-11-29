"""Read-only, stdlib-only no-card deployment inventory; never imports model engines."""
import glob
import hashlib
import json
from pathlib import Path
import platform
import shutil
import socket
import subprocess

project = Path('/root/autodl-tmp/shopping-agent')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


result = {'hostname': socket.gethostname(), 'python': platform.python_version(),
          'gpu_devices': glob.glob('/dev/nvidia*'), 'project_exists': project.is_dir(),
          'disk': shutil.disk_usage('/root/autodl-tmp')._asdict()}
for name in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
    path = Path(name)
    if path.exists():
        result[name] = path.read_text().strip()
if project.is_dir():
    result['config_sha256'] = {n: sha(project / n) for n in ('pyproject.toml', 'uv.lock') if (project / n).is_file()}
    result['paths'] = {n: {'exists': (project / n).exists(), 'bytes': (project / n).stat().st_size if (project / n).is_file() else None}
                       for n in ('.venv/bin/python', 'environments/ShopSimulator/.venv-shopsim/bin/python',
                       'outputs/pilots/budget-recovery/mix-20261125-1856/control/merged/model.safetensors',
                       'outputs/smoke/grpo-recovery/grpo-smoke-20261126-2108/exported/lora_adapter/adapter_model.safetensors',
                       'outputs/audit/grpo-smoke-20261126-2108/grpo-smoke-two-updates.adapter.tar.gz')}
result['deployment_dirs'] = [str(p) for p in Path('/root/autodl-tmp').glob('grpo-recovery*')]
result['processes'] = subprocess.run(['ps', '-eo', 'pid,ppid,etimes,comm'], text=True, capture_output=True).stdout
print(json.dumps(result, indent=2))
