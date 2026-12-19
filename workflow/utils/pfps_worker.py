#!/usr/bin/env python3
"""VASP allocations of one pFPS-QBC labeling wave (driven by workflow/pfps_qbc.py).

  allocate WAVE --partition P --worker K --walltime T --name NAME --stall-seconds S
      On the main allocation's node: one 4-GPU interactive allocation through pCNF's run_allocation
      (recorded job ID, verified release). 16V100 uses pCNF's own 4-GPU command (huge-gpu); 4V100,
      the 32 GB cards for runs that ran out of memory on 16 GB, uses the same command with
      -p 4V100 --qos=improper-gpu.
  vasp WAVE --partition P --worker K --walltime-seconds W --stall-seconds S
      Inside that allocation: claims the wave's tasks for partition P (O_EXCL claim files, so the
      allocations of one wave share the work) and runs each with pfps_vasp_run.sh (next to this file) on its own
      GPUs (2-GPU runs prefer an NVLink pair) and the physical cores nearest them. Largest tasks are
      claimed first. A run whose OUTCAR has not changed for S seconds is killed and marked stalled.
      No task is claimed with less than CLAIM_MARGIN seconds of the allocation left.

Each finished run leaves worker_result.json in its calculation directory and WAVE/results/<task>.json;
pfps_qbc.py classifies the outcome. Every POLL seconds the GPU memory and peak resident memory of each
VASP process and the cgroup memory go to monitor.jsonl in the worker directory.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "pfps_vasp_run.sh"
POLL = 15.0
KILL_GRACE = 60.0
CLAIM_MARGIN = 3600.0
INHERITED_LIMITS = ("OMP_THREAD_LIMIT", "OMP_MAX_ACTIVE_LEVELS", "OMP_DYNAMIC", "MKL_DYNAMIC", "MALLOC_ARENA_MAX")


def signal_group(proc, signum):
    try:
        os.killpg(proc.pid, signum)
    except OSError:
        pass


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


def seconds(walltime):
    """Slurm [D-]HH:MM:SS to seconds."""
    days, _, clock = walltime.rpartition("-")
    hours, minutes, secs = (int(part) for part in clock.split(":"))
    return (int(days) if days else 0) * 86400 + hours * 3600 + minutes * 60 + secs


# ---------------------------------------------------------------- allocation helper (main node)

def allocation_4v100(command, *, gpus, walltime, name, account="sjtu-caoxiaoming"):
    """pCNF's 4-GPU srun command on the 32 GB 4V100 cards (QoS improper-gpu) instead of 16V100."""
    if gpus != 4:
        raise ValueError("the 4V100 fallback is a 4-GPU allocation")
    return ["srun", f"--account={account}", "-p", "4V100", "--gres=gpu:4", "--qos=improper-gpu",
            "--nodes=1", "--ntasks=1", "--cpu-bind=none", f"--time={walltime}",
            f"--job-name={name}", "--pty", "bash", "-c", "exec " + shlex.join(command)]


def allocate(args):
    wave = args.wave.resolve()
    root = wave.parents[3]                       # WORKDIR/rounds/NNNN/waves/WW
    sys.path.insert(0, str(root / "snapshot"))
    from workflow.utils import cnf_qbc_slurm as slurm

    if args.partition == "4V100":
        def command_4v100(command, *, gpus, walltime, name):
            return allocation_4v100(command, gpus=gpus, walltime=walltime, name=name, account=slurm.ACCOUNT)

        slurm.allocation_command = command_4v100   # this process only
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "vasp", str(wave), "--partition", args.partition,
               "--worker", str(args.worker), "--walltime-seconds", str(seconds(args.walltime)),
               "--stall-seconds", str(args.stall_seconds)]
    slurm.run_allocation(command, wave / f"worker_{args.partition}_{args.worker}", gpus=4,
                         walltime=args.walltime, name=args.name)


# ---------------------------------------------------------------- packing worker (inside the allocation)

def cpu_list(text):
    cpus = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        if lo.strip().isdigit():
            cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def topology(n):
    """NVLink adjacency and CPU affinity of the visible GPUs, from nvidia-smi topo -m."""
    try:
        text = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    lines = [line for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines() if line.strip()]
    if not lines:
        return None, None
    header = [cell.strip() for cell in lines[0].split("\t")]
    rows = {}
    for line in lines[1:]:
        cells = [cell.strip() for cell in line.split("\t")]
        if re.fullmatch(r"GPU\d+", cells[0]):
            rows[int(cells[0][3:])] = dict(zip(header, cells))
    if sorted(rows) != list(range(n)):
        return None, None
    nvlink = [[rows[i].get(f"GPU{j}", "").startswith("NV") for j in range(n)] for i in range(n)]
    return nvlink, [cpu_list(rows[i].get("CPU Affinity", "")) for i in range(n)]


def cpu_blocks(allowed, affinity, n):
    """Equal blocks of whole physical cores (SMT siblings together), each given to the GPU it overlaps most."""
    cores = {}
    for cpu in sorted(allowed):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = (int(topo.joinpath("physical_package_id").read_text()), int(topo.joinpath("core_id").read_text()))
        cores.setdefault(key, []).append(cpu)
    ordered = [cores[key] for key in sorted(cores)]
    per = len(ordered) // n
    if per < 1:
        raise RuntimeError(f"{len(ordered)} physical cores for {n} GPUs")
    blocks = [sorted(c for core in ordered[i * per:(i + 1) * per] for c in core) for i in range(n)]
    if affinity is None:
        return blocks, per
    assigned, left = [None] * n, list(range(n))
    for gpu in range(n):
        best = max(left, key=lambda b: len(set(blocks[b]) & affinity[gpu]))
        assigned[gpu] = blocks[best]
        left.remove(best)
    return assigned, per


def choose(free, k, nvlink):
    if len(free) < k:
        return None
    if k == 2 and nvlink is not None:
        for pair in itertools.combinations(free, 2):
            if nvlink[pair[0]][pair[1]]:
                return list(pair)
    return free[:k]


def nvidia(query, fields):
    try:
        text = subprocess.run(["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[part.strip() for part in line.split(",")] for line in text.splitlines() if line.strip()]


def vasp_processes(calcs):
    """vasp_gam processes whose working directory is one of CALCS (real paths)."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.joinpath("comm").read_text().strip() != "vasp_gam":
                continue
            cwd = os.readlink(entry / "cwd")
            if cwd not in calcs:
                continue
            status = dict(re.findall(r"^(VmRSS|VmHWM|Threads):\s+(\d+)", entry.joinpath("status").read_text(), re.M))
            found.append({"pid": int(entry.name), "calc": cwd, "rss_kib": int(status.get("VmRSS", 0)),
                          "hwm_kib": int(status.get("VmHWM", 0)), "threads": int(status.get("Threads", 0))})
        except (OSError, ValueError):
            continue
    return found


def cgroup_memory():
    values = {}
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return values
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            root, names = Path("/sys/fs/cgroup"), ("memory.current", "memory.peak", "memory.max")
        elif "memory" in controllers.split(","):
            root, names = Path("/sys/fs/cgroup/memory"), ("memory.usage_in_bytes", "memory.max_usage_in_bytes",
                                                         "memory.limit_in_bytes")
        else:
            continue
        level = root / path.lstrip("/")
        while True:
            for name in names:
                try:
                    values[f"{level.relative_to(root)}/{name}"] = int(level.joinpath(name).read_text().split()[0])
                except (OSError, ValueError):
                    pass
            if level == root:
                break
            level = level.parent
    return values


class Worker:
    def __init__(self, args):
        self.wave = args.wave.resolve()
        self.partition, self.worker = args.partition, args.worker
        self.stall = float(args.stall_seconds)
        self.deadline = time.time() + args.walltime_seconds - CLAIM_MARGIN
        self.home = self.wave / f"worker_{self.partition}_{self.worker}"
        self.home.mkdir(parents=True, exist_ok=True)
        self.job = os.environ["SLURM_JOB_ID"]
        self.host = os.uname().nodename
        self.running, self.peaks = {}, {}

    def event(self, kind, **fields):
        with (self.home / "events.jsonl").open("a") as handle:
            handle.write(json.dumps({"t": round(time.time(), 1), "event": kind, **fields}) + "\n")
        print(time.strftime("%H:%M:%S"), kind, json.dumps(fields), flush=True)

    def tasks(self):
        tasks = [json.loads(path.read_text()) for path in sorted((self.wave / "tasks").glob("*.json"))]
        tasks = [t for t in tasks if t["partition"] == self.partition]
        return sorted(tasks, key=lambda t: (-t["ngpu"], -t["n_atoms"], t["task"]))

    def claim(self, task):
        path = self.wave / "claims" / f"{task['task']}.json"
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(descriptor, "w") as handle:
            handle.write(json.dumps({"worker": self.home.name, "job_id": self.job, "host": self.host,
                                     "t": time.time()}) + "\n")
        return True

    def sample(self):
        calcs = {job["real"]: name for name, job in self.running.items()}
        procs = vasp_processes(set(calcs))
        calc_of = {p["pid"]: calcs[p["calc"]] for p in procs}
        apps = []
        for row in nvidia("compute-apps", "pid,gpu_bus_id,used_memory"):
            if len(row) == 3 and row[0].isdigit():
                apps.append({"pid": int(row[0]), "bus": row[1], "mib": int(row[2]) if row[2].isdigit() else None,
                             "task": calc_of.get(int(row[0]))})
        totals = {}
        for app in apps:
            if app["task"] and app["mib"] is not None:
                totals.setdefault(app["task"], [0, 0])[0] += app["mib"]
        for proc in procs:
            totals.setdefault(calcs[proc["calc"]], [0, 0])[1] += proc["hwm_kib"]
        for name, (mib, hwm) in totals.items():
            peak = self.peaks.setdefault(name, {"gpu_mib": 0, "hwm_kib": 0})
            peak["gpu_mib"], peak["hwm_kib"] = max(peak["gpu_mib"], mib), max(peak["hwm_kib"], hwm)
        with (self.home / "monitor.jsonl").open("a") as handle:
            handle.write(json.dumps({"t": round(time.time(), 1),
                                     "gpus": nvidia("gpu", "index,pci.bus_id,memory.used,memory.total,utilization.gpu"),
                                     "apps": apps, "procs": procs, "cgroup": cgroup_memory()}) + "\n")

    def finish(self, name, job, code, killed=False):
        record = {"task": name, "calc": job["calc"], "exit": code, "killed": killed, "stalled": bool(job["stalled"]),
                  "elapsed_s": round(time.time() - job["start"], 1), "ngpu": len(job["slots"]), "gpus": job["gpus"],
                  "cpus": job["cpus"], "env": job["env"], "host": self.host, "job_id": self.job,
                  "partition": self.partition, "worker": self.home.name,
                  "gpu_mib_peak": self.peaks.get(name, {}).get("gpu_mib"),
                  "hwm_kib_peak": self.peaks.get(name, {}).get("hwm_kib")}
        atomic_json(Path(job["calc"]) / "worker_result.json", record)
        atomic_json(self.wave / "results" / f"{name}.json", record)
        self.event("finish", **{k: v for k, v in record.items() if k != "cpus"})

    def stop(self, signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for job in self.running.values():
            signal_group(job["proc"], signal.SIGTERM)
        deadline = time.time() + 20
        for job in self.running.values():
            try:
                job["proc"].wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                signal_group(job["proc"], signal.SIGKILL)
        for name, job in list(self.running.items()):
            self.finish(name, job, job["proc"].poll(), killed=True)
        self.event("signal", signum=signum, killed=sorted(self.running))
        sys.exit(128 + signum)

    def run(self):
        gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
        partition = os.environ.get("SLURM_JOB_PARTITION")
        if len(gpus) != 4 or partition != self.partition:
            raise RuntimeError(f"expected 4 GPUs of {self.partition}, got {gpus} on {partition}")
        if not RUNNER.is_file():
            raise FileNotFoundError(RUNNER)
        nvlink, affinity = topology(len(gpus))
        blocks, cores_per_gpu = cpu_blocks(os.sched_getaffinity(0), affinity, len(gpus))
        self.event("start", job=self.job, host=self.host, gpus=gpus, nvlink=nvlink, cpu_blocks=blocks,
                   omp_threads=cores_per_gpu)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        pending, free, next_sample = self.tasks(), list(range(len(gpus))), 0.0
        while True:
            if time.time() < self.deadline:
                for task in list(pending):
                    slots = choose(free, task["ngpu"], nvlink)
                    if slots is None:
                        continue
                    pending.remove(task)
                    if not self.claim(task):
                        continue
                    self.launch(task, slots, gpus, blocks, cores_per_gpu)
                    free = [s for s in free if s not in slots]
            elif pending:
                self.event("deadline", unclaimed=[t["task"] for t in pending])
                pending = []
            if not self.running and not any(t["ngpu"] <= len(gpus) for t in pending):
                break
            if time.time() >= next_sample:
                self.sample()
                next_sample = time.time() + POLL
            for name, job in list(self.running.items()):
                code = job["proc"].poll()
                if code is None:
                    if job["stalled"]:
                        if time.time() - job["stalled"] > KILL_GRACE:
                            signal_group(job["proc"], signal.SIGKILL)
                    elif time.time() - self.last_change(job) > self.stall:
                        job["stalled"] = time.time()
                        self.event("stalled", task=name)
                        signal_group(job["proc"], signal.SIGTERM)
                    continue
                del self.running[name]
                free = sorted(free + job["slots"])
                self.finish(name, job, code)
            time.sleep(2)
        self.event("done")

    @staticmethod
    def last_change(job):
        path = Path(job["calc"]) / "OUTCAR"
        return max(job["start"], (path if path.exists() else Path(job["calc"])).stat().st_mtime)

    def launch(self, task, slots, gpus, blocks, cores_per_gpu):
        calc = Path(task["calc"])
        cpus = sorted(c for s in slots for c in blocks[s])
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus[s] for s in slots),
                   OMP_NUM_THREADS=str(cores_per_gpu), **task.get("env", {}))
        for key in INHERITED_LIMITS:  # pCNF's thread_env reaches us through run_allocation; VASP ran without them
            env.pop(key, None)
        with (calc / "runner.log").open("w") as out:
            proc = subprocess.Popen(["bash", str(RUNNER), str(calc)], env=env, stdout=out, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True,
                                    preexec_fn=lambda cpus=cpus: os.sched_setaffinity(0, cpus))
        self.running[task["task"]] = {"calc": str(calc), "real": os.path.realpath(calc), "proc": proc, "slots": slots,
                                      "cpus": cpus, "gpus": env["CUDA_VISIBLE_DEVICES"], "env": task.get("env", {}),
                                      "start": time.time(), "stalled": False}
        self.event("launch", task=task["task"], gpus=env["CUDA_VISIBLE_DEVICES"], cpus=cpus, env=task.get("env", {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("allocate", "vasp"))
    parser.add_argument("wave", type=Path)
    parser.add_argument("--partition", choices=("16V100", "4V100"), required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--walltime", help="allocate: Slurm wall time")
    parser.add_argument("--name", help="allocate: Slurm job name")
    parser.add_argument("--walltime-seconds", type=float, help="vasp: wall time of this allocation")
    parser.add_argument("--stall-seconds", type=float, required=True)
    args = parser.parse_args()
    if args.mode == "allocate":
        if not args.walltime or not args.name:
            parser.error("allocate needs --walltime and --name")
        allocate(args)
    else:
        if args.walltime_seconds is None:
            parser.error("vasp needs --walltime-seconds")
        print(f"CNFQBC_JOB_ID={os.environ['SLURM_JOB_ID']}", flush=True)
        Worker(args).run()


if __name__ == "__main__":
    main()
