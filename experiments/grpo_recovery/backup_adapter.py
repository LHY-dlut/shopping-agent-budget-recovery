"""Resume the known smoke-adapter archive via existing OpenSSH SFTP; never opens an instance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

REMOTE = '/root/autodl-tmp/shopping-agent/outputs/audit/grpo-smoke-20261126-2108/grpo-smoke-two-updates.adapter.tar.gz'
EXPECTED_SHA = '35cd0525afdfe08bf6605caa78d5ad28ecf458e041b91588679f1ad24134dc10'
EXPECTED_BYTES = 29726336


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def quote(value):
    value = str(value).replace('\\', '/')
    if any(c in value for c in ('\n', '\r', '\0', '"')):
        raise ValueError('invalid SFTP path')
    return '"' + value + '"'


def backup(host, port, identity, destination, *, execute=False, timeout=600, runner=subprocess.run):
    import re
    if not re.fullmatch(r'[A-Za-z0-9.-]+', host) or not 0 < int(port) < 65536 or not 0 < timeout <= 1800:
        raise ValueError('invalid SSH address, port or time bound')
    destination = Path(destination).resolve()
    partial = destination.with_suffix(destination.suffix + '.partial')
    command = ['sftp', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', '-oConnectTimeout=15', '-P', str(port),
               '-i', str(Path(identity)), '-b', '<temporary-batch-file>', 'root@' + host]
    result = {'status': 'PLANNED', 'argv': command, 'remote': REMOTE, 'destination': str(destination),
              'expected_sha256': EXPECTED_SHA, 'expected_bytes': EXPECTED_BYTES, 'gpu': 'NOT_RUN'}
    if not execute:
        return result
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != EXPECTED_BYTES or sha(destination) != EXPECTED_SHA:
            raise ValueError('existing backup differs; refusing overwrite')
        return dict(result, status='ALREADY_VERIFIED')
    if partial.exists() and partial.stat().st_size > EXPECTED_BYTES:
        raise ValueError('partial backup is larger than the source archive')
    # A corrupt existing prefix can make reget fail its final checksum. Preserve
    # that partial for diagnosis; never silently call it a completed backup.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n', suffix='.sftp', delete=False) as batch:
        batch.write('reget ' + quote(REMOTE) + ' ' + quote(partial) + '\n')
        batch_path = Path(batch.name)
    try:
        command[command.index('<temporary-batch-file>')] = str(batch_path)
        process = runner(command, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=timeout, check=False)
        if process.returncode:
            raise RuntimeError(f'SFTP exited {process.returncode}: {process.stderr[-2000:]}')
        if not partial.is_file() or partial.stat().st_size != EXPECTED_BYTES or sha(partial) != EXPECTED_SHA:
            raise ValueError('adapter archive checksum/size failed; partial preserved')
        partial.replace(destination)
        result.update(status='BACKUP_VERIFIED', actual_sha256=sha(destination))
        destination.with_suffix(destination.suffix + '.receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        return result
    finally:
        batch_path.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', required=True)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--identity', required=True, type=Path)
    p.add_argument('--destination', required=True, type=Path)
    p.add_argument('--timeout-seconds', type=int, default=600)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    print(json.dumps(backup(a.host, a.port, a.identity, a.destination, execute=a.execute, timeout=a.timeout_seconds), indent=2))


if __name__ == '__main__':
    main()
