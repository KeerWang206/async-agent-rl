"""Run one WebShop benchmark when both local GPUs are free. No external jobs are signalled."""

import argparse
import subprocess
import time
from pathlib import Path

import psutil


def occupied():
    query = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(pid) for pid in query.splitlines() if pid.strip()}


def free():
    query = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    values = [int(x) for x in query.splitlines()]
    return len(values) == 2 and min(values) >= 44000 and not occupied()


def foreign(pids, process):
    return pids - {process.pid} - {p.pid for p in process.children(recursive=True)}


def launch(root, axis):
    command = (
        [
            "bash",
            "scripts/fsdp_replay.sh",
            "runs/frozen12",
            "runs/fixed_plan",
            str(root),
        ]
        if axis == "fsdp"
        else ["bash", "scripts/crossover.sh", str(root), "stack", "12"]
    )
    root.mkdir(exist_ok=True)
    target = root / "job.txt"
    if target.exists() and target.read_text() != axis:
        raise ValueError("wrong experiment type")
    target.write_text(axis)
    if (root / "DONE").exists():
        raise FileExistsError("already completed")
    pause = root / "PAUSE"
    signal = root / "YIELD"
    while not pause.exists():
        print(time.ctime(), "waiting for two idle GPUs", flush=True)
        while not free():
            if pause.exists():
                return
            time.sleep(10)
        time.sleep(3)
        if pause.exists() or not free():
            continue
        if signal.exists():
            signal.rename(root / f"yield_{time.time_ns()}")
        print(time.ctime(), "starting", axis, flush=True)
        with subprocess.Popen(command) as child:
            process = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    outsiders = foreign(occupied(), process)
                except psutil.NoSuchProcess:
                    break
                except (ValueError, subprocess.SubprocessError):
                    outsiders = {-1}
                if outsiders or pause.exists():
                    print(time.ctime(), "yielding at next safe point", flush=True)
                    signal.touch()
                    break
                time.sleep(3)
            rc = child.wait()
        if rc:
            raise RuntimeError(f"child exited with {rc}, inspect logs")
        if not signal.exists():
            (root / "DONE").touch()
            print(time.ctime(), "completed", flush=True)
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("axis", choices=["fsdp", "stack"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    launch(args.root, args.axis)
