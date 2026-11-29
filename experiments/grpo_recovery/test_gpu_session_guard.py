"""CPU-only deadline tests; never signal a real process or cloud instance."""
import json
from pathlib import Path
import signal
import sys

import gpu_session_guard as guard


def stat(pid, ppid, ticks):
    fields = ['S', str(ppid)] + ['0'] * 17 + [str(ticks)] + ['0'] * 10
    return f'{pid} (python worker) ' + ' '.join(fields)


def test_logging_disk_full_is_not_fatal():
    class FullDisk:
        def write_text(self, *a, **kw):
            raise OSError('no space left on device')
    guard.best_save(FullDisk(), {'event': 'deadline'})


def test_guard_kills_only_owned_identities_and_descendants(tmp_path, monkeypatch):
    # The production guard is Linux-only; provide the Linux signal constant in
    # this Windows CPU fixture rather than weakening the termination assertion.
    monkeypatch.setattr(guard.signal, 'SIGKILL', 9, raising=False)
    proc = tmp_path / 'proc'; proc.mkdir()
    for pid, ppid, ticks in ((3, 1, 22), (4, 3, 24), (99, 1, 30), (8, 1, 80)):
        p = proc / str(pid); p.mkdir(); (p / 'stat').write_text(stat(pid, ppid, ticks))
    session = tmp_path / 'session'; session.mkdir()
    (session / 'session.json').write_text(json.dumps({'hard_deadline_unix': 90, 'copy_deadline_unix': 200}))
    # PID8 was reused: its actual start time is80, old registration says70.
    (session / 'owned-jobs.json').write_text(json.dumps({'3': {'ppid': 1, 'start_ticks': 22}, '8': {'ppid': 1, 'start_ticks': 70}}))
    real_path = Path
    def mapped(*args):
        return proc.joinpath(*map(str, args[1:])) if args and args[0] == '/proc' else real_path(*args)
    monkeypatch.setattr(guard, 'Path', mapped)
    monkeypatch.setattr(guard.time, 'time', lambda: 100)
    monkeypatch.setattr(guard.time, 'sleep', lambda _: None)
    signals, shutdowns = [], []
    monkeypatch.setattr(guard.os, 'kill', lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(guard, 'shutdown', lambda s, why: shutdowns.append(why))
    monkeypatch.setattr(sys, 'argv', ['guard', '--session', str(session)])
    guard.main()
    assert {pid for pid, _ in signals} == {3, 4}
    assert (3, signal.SIGTERM) in signals and (4, signal.SIGKILL) in signals
    assert shutdowns == ['authorized three-hour hard deadline']


def test_copy_timeout_requests_shutdown_without_waiting_three_hours(tmp_path, monkeypatch):
    session = tmp_path / 'session'; session.mkdir()
    (session / 'session.json').write_text(json.dumps({'hard_deadline_unix': 1000, 'copy_deadline_unix': 50}))
    proc = tmp_path / 'empty-proc'; proc.mkdir()
    real_path = Path
    monkeypatch.setattr(guard, 'Path', lambda *a: proc if a == ('/proc',) else real_path(*a))
    monkeypatch.setattr(guard.time, 'time', lambda: 100)
    monkeypatch.setattr(guard.time, 'sleep', lambda _: None)
    shutdowns = []
    monkeypatch.setattr(guard, 'shutdown', lambda s, why: shutdowns.append(why))
    monkeypatch.setattr(sys, 'argv', ['guard', '--session', str(session)])
    guard.main()
    assert shutdowns == ['copy readiness timeout']


def test_completed_shutdown_marker_exits_without_signals(tmp_path, monkeypatch):
    (tmp_path / 'session.json').write_text(json.dumps({'hard_deadline_unix': 1, 'copy_deadline_unix': 1}))
    (tmp_path / 'shutdown-handled.json').write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['guard', '--session', str(tmp_path)])
    monkeypatch.setattr(guard, 'shutdown', lambda *a: (_ for _ in ()).throw(AssertionError('unexpected shutdown')))
    guard.main()


def test_verified_workload_marker_ends_copy_wait_but_not_hard_deadline(tmp_path, monkeypatch):
    session = tmp_path / 'session'; session.mkdir()
    (session / 'session.json').write_text(json.dumps({'hard_deadline_unix': 1000, 'copy_deadline_unix': 50}))
    (session / 'workload-ready.json').write_text('{"full_model_hash":"VERIFIED"}')
    proc = tmp_path / 'proc'; proc.mkdir()
    real_path = Path
    monkeypatch.setattr(guard, 'Path', lambda *a: proc if a == ('/proc',) else real_path(*a))
    moments = iter([100, 1100])
    monkeypatch.setattr(guard.time, 'time', lambda: next(moments))
    monkeypatch.setattr(guard.time, 'sleep', lambda _: None)
    called = []
    monkeypatch.setattr(guard, 'shutdown', lambda s, why: called.append(why))
    monkeypatch.setattr(sys, 'argv', ['guard', '--session', str(session)])
    guard.main()
    assert called == ['authorized three-hour hard deadline']
