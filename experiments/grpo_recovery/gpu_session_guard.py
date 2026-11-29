"""Independent GPU session deadline; log failure must never prevent shutdown."""
import argparse
import json
import os
from pathlib import Path
import signal
import time


def process_identity(pid):
    raw = Path('/proc', str(pid), 'stat').read_text()
    fields = raw[raw.rindex(')') + 2:].split()
    return {'ppid': int(fields[1]), 'start_ticks': int(fields[19])}


def best_save(path, value):
    try:
        path.write_text(json.dumps(value, indent=2) + '\n')
    except OSError:
        pass  # A full disk must not disable the authorized deadline.


def shutdown(session, reason):
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = (path / 'cmdline').read_bytes().split(b'\0')
            if args[:3] == [b'/bin/supervisord', b'-c', b'/init/supervisor/supervisor.ini']:
                best_save(session / 'shutdown-request.json', {'unix_time': time.time(), 'reason': reason, 'billing': 'NOT_QUERIED'})
                os.kill(int(path.name), signal.SIGTERM)
                return
        except OSError:
            continue
    raise RuntimeError('platform supervisor not found')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    info = json.loads((session / 'session.json').read_text())
    owned = {}
    while True:
        if (session / 'shutdown-handled.json').exists():
            return
        try:
            registered = json.loads((session / 'owned-jobs.json').read_text())
            owned.update({int(pid): identity for pid, identity in registered.items()})
        except (OSError, ValueError):
            pass
        # Only descend from explicitly registered session-owned processes.
        process_table = {}
        for p in Path('/proc').iterdir():
            if p.name.isdigit():
                try: process_table[int(p.name)] = process_identity(int(p.name))
                except (OSError, ValueError, IndexError): pass
        changed = True
        while changed:
            changed = False
            for pid, identity in process_table.items():
                parent = identity['ppid']
                if pid not in owned and parent in owned and parent in process_table and process_table[parent]['start_ticks'] == owned[parent]['start_ticks']:
                    owned[pid] = identity; changed = True
        best_save(session / 'observed-owned-jobs.json', owned)
        now = time.time()
        copy_timeout = now >= info['copy_deadline_unix'] and not (session / 'workload-ready.json').exists()
        if now >= info['hard_deadline_unix'] or copy_timeout:
            reason = 'copy readiness timeout' if copy_timeout else info.get('deadline_reason', 'authorized three-hour hard deadline')
            best_save(session / 'deadline-reached.json', {'unix_time': now, 'reason': reason})
            for pid, identity in sorted(owned.items(), reverse=True):
                try:
                    if process_identity(pid)['start_ticks'] == identity['start_ticks']:
                        os.kill(pid, signal.SIGTERM)
                except (OSError, ValueError, IndexError): pass
            time.sleep(5)
            for pid, identity in owned.items():
                try:
                    if process_identity(pid)['start_ticks'] == identity['start_ticks']:
                        os.kill(pid, signal.SIGKILL)
                except (OSError, ValueError, IndexError): pass
            shutdown(session, reason)
            return
        time.sleep(2)


if __name__ == '__main__':
    main()
