"""Interactive Slurm allocations with recorded IDs and verified release."""
from __future__ import annotations

import errno
import os
import pty
import re
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from workflow.utils.cnf_qbc_common import atomic_json, clean_slurm_env, thread_env


ACCOUNT = "sjtu-caoxiaoming"   # every SAI allocation bills this account explicitly


def allocation_command(command, *, gpus, walltime, name):
    partition, qos = ("4V100", "improper-gpu") if gpus == 1 else ("16V100", "huge-gpu")
    if gpus not in (1, 4):
        raise ValueError("Only the confirmed 1+4 GPU allocation scheme is supported")
    return ["srun", f"--account={ACCOUNT}", "-p", partition, f"--gres=gpu:{gpus}", f"--qos={qos}",
            "--nodes=1", "--ntasks=1", "--cpu-bind=none", f"--time={walltime}",
            f"--job-name={name}", "--pty", "bash", "-c", "exec " + shlex.join(command)]


def active_job(job_id):
    result = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%A|%T"],
                            capture_output=True, text=True, env=clean_slurm_env())
    if result.returncode and "Invalid job id" not in result.stderr:
        raise RuntimeError(f"Cannot verify Slurm release: {result.stderr}")
    return any(line.split("|")[0] == str(job_id) for line in result.stdout.splitlines())


def cancel_job(job_id):
    if job_id is not None:
        subprocess.run(["scancel", str(int(job_id))], check=False, env=clean_slurm_env())


CHILD_PATTERNS = ("**/rounds/*/slurm/command.json",            # committee
                  "**/rounds/*/slurm_nll/*/command.json",      # sharded CNF NLL
                  "**/vasp/*/attempt_*/slurm/command.json")    # two-step VASP labels


def cleanup_children(watch_dir):
    import json
    command_files = [path for pattern in CHILD_PATTERNS for path in Path(watch_dir).glob(pattern)]
    for command_file in command_files:
        directory = command_file.parent
        active = directory / "active.json"
        job_ids = []
        if active.exists():
            job_ids.append(json.loads(active.read_text())["job_id"])
        else:
            # Close the SIGKILL race between submitting srun and recording its ID.
            # Child names include the unique MAIN job ID, and command.json is
            # written before submission, so this cannot match another campaign.
            args = json.loads(command_file.read_text())
            name = next(arg.split("=", 1)[1] for arg in args if arg.startswith("--job-name="))
            query = subprocess.run(["squeue", "-h", "--me", "-n", name, "-o", "%A|%j"],
                                   capture_output=True, text=True, check=True, env=clean_slurm_env())
            job_ids.extend(int(line.split("|", 1)[0]) for line in query.stdout.splitlines()
                           if line.split("|", 1)[1] == name)
        for job_id in job_ids:
            if active_job(job_id):
                cancel_job(job_id)
                verify_release(job_id, directory, -signal.SIGTERM)


def verify_release(job_id, directory, exit_code):
    if job_id is None:
        raise RuntimeError("Allocation ended without a recorded Slurm job ID")
    for _ in range(30):
        if not active_job(job_id):
            break
        time.sleep(1)
    else:
        cancel_job(job_id)
        raise RuntimeError(f"Job {job_id} did not release its allocation")
    accounting = subprocess.run(
        ["sacct", "-j", str(job_id), "-n", "-P",
         "--format=JobID,State,ExitCode,Elapsed,Start,End,AllocTRES%100"],
        capture_output=True, text=True, env=clean_slurm_env())
    atomic_json(directory / "allocation.json", {
        "job_id": job_id, "exit_code": exit_code, "resources_released": True,
        "sacct": accounting.stdout, "sacct_stderr": accounting.stderr,
    })
    print(f"Slurm job {job_id}: resources_released=true exit_code={exit_code}", flush=True)


def run_allocation(command, directory, *, gpus, walltime, name, watch_dir=None):
    """A real PTY supports nested interactive srun even when logs are redirected.

    The login-node supervisor (watch_dir) also cleans up a live committee job if
    the main allocation is killed before its own SIGTERM handler can run.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    args = allocation_command(command, gpus=gpus, walltime=walltime, name=name)
    atomic_json(directory / "command.json", args)
    print(shlex.join(args), flush=True)
    master, slave = pty.openpty()
    process = subprocess.Popen(args, stdin=slave, stdout=slave, stderr=slave,
                               env=thread_env(clean_slurm_env()), start_new_session=True)
    os.close(slave)
    job_id, partial, code = None, "", None
    previous_handlers = {}

    def stop(signum, _frame):
        raise InterruptedError(f"Received signal {signum}")

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, stop)
    try:
        with (directory / "slurm.log").open("a", buffering=1) as log:
            while True:
                ready, _, _ = select.select([master], [], [], 1)
                if ready:
                    try:
                        output = os.read(master, 65536)
                    except OSError as error:
                        if error.errno != errno.EIO:
                            raise
                        output = b""
                    if output:
                        text = output.decode(errors="replace")
                        log.write(text)
                        sys.stdout.write(text)
                        sys.stdout.flush()
                        partial += text
                        found = re.search(r"(?:srun: job |CNFQBC_JOB_ID=)(\d+)", partial)
                        if found and job_id is None:
                            job_id = int(found[1])
                            atomic_json(directory / "active.json", {"job_id": job_id, "name": name})
                        partial = partial[-8192:]
                    elif process.poll() is not None:
                        break
                elif process.poll() is not None:
                    break
            code = process.wait()
    finally:
        # Ignore repeat termination while cleaning up our exact submitted jobs.
        for signum in previous_handlers:
            signal.signal(signum, signal.SIG_IGN)
        if process.poll() is None:
            cancel_job(job_id)
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if watch_dir is not None:
            # Main may have hit a wall-time limit or been externally cancelled.
            cleanup_children(watch_dir)
        os.close(master)
        try:
            verify_release(job_id, directory, code if code is not None else process.returncode)
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
    if code:
        raise subprocess.CalledProcessError(code, args)


def announce_job():
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        raise RuntimeError("GPU workloads must run inside an interactive Slurm allocation")
    print(f"CNFQBC_JOB_ID={job_id}", flush=True)
