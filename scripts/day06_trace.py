#!/usr/bin/env python3
"""Capture small instrumented windows separately from SLO measurements."""
import os
import json
import socket
import subprocess as sp
import time
from pathlib import Path
from day05_sweep import SERVER, ENV, get, warm, stop_process, MODEL

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("DAY06_RUN_DIR", ROOT / "runs/day06")).resolve()
for rate in (1, 4):
    folder = D / ("trace-r" + str(rate))
    folder.mkdir(exist_ok=False)
    trace = folder / "torch"
    trace.mkdir()
    config = {"profiler": "torch", "torch_profiler_dir": str(trace),
              "torch_profiler_with_stack": False, "ignore_frontend": True}
    server_cmd = SERVER + ["--profiler-config", json.dumps(config)]
    cmd = json.loads((D / "long-r1-s42/client.command.json").read_text())
    for flag, value in (("--request-rate", str(rate)), ("--num-prompts", "12"),
                        ("--result-dir", str(folder)), ("--seed", "42")):
        cmd[cmd.index(flag) + 1] = value
    cmd.append("--profile")
    (folder / "config.json").write_text(json.dumps({"server": server_cmd, "client": cmd}, indent=2))
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 8000))
    server = client = None
    with (folder / "server.log").open("w") as log:
        try:
            server = sp.Popen(server_cmd, env=ENV, stdout=log, stderr=sp.STDOUT,
                              start_new_session=True)
            deadline = time.monotonic() + 240
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Profiler server exited")
                try:
                    get("/health")
                    break
                except Exception:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Readiness timeout")
                    time.sleep(1)
            warm()
            with (folder / "client.log").open("w") as clog:
                client = sp.Popen(cmd, env=ENV, cwd=ROOT, stdout=clog,
                                  stderr=sp.STDOUT, start_new_session=True)
                client.wait(timeout=240)
                if client.returncode:
                    raise RuntimeError("Profiler client failed")
            print("Trace completed", rate, flush=True)
        except BaseException as e:
            (folder / "abort.json").write_text(json.dumps({"reason": str(e)}))
            raise
        finally:
            stop_process(client)
            stop_process(server)
