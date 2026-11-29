"""Stop only the vLLM process group started by this session's identified driver."""
import os
from pathlib import Path
import signal
import socket
import sys
import time

arm, session=sys.argv[1:]
root=Path.cwd()
if arm not in ("standard","focused") or root.name!=session:
    raise SystemExit("unexpected run scope")
driver=int((root/arm/"service-driver.pid").read_text())
proc=Path("/proc")/str(driver)
if not proc.exists():
    raise SystemExit("recorded driver already exited; inspect GPU and port")
cmd=(proc/"cmdline").read_bytes().split(b"\0")
if not all(x.encode() in cmd for x in ("session.sh","serve",arm,session)) or os.getsid(driver)!=driver:
    raise SystemExit("driver command/lease changed")
kids=(proc/"task"/str(driver)/"children").read_text().split()
if len(kids)!=1:
    raise SystemExit("unexpected service tree")
pid=int(kids[0])
if (Path("/proc")/str(pid)/"comm").read_text().strip()!="timeout" or os.getpgid(pid)!=pid or os.getsid(pid)!=driver:
    raise SystemExit("unexpected bounded service group")
os.kill(pid,signal.SIGTERM)
for _ in range(60):
    with socket.socket() as sock:
        sock.settimeout(.2)
        if not proc.exists() and sock.connect_ex(("127.0.0.1",18122))!=0:
            print("stopped",arm,driver,pid); break
    time.sleep(.5)
else:
    raise SystemExit("service shutdown incomplete")
