#!/usr/bin/env python3
"""fpga_submit.py: run one ELF on a FireSim FPGA through a shared queue and collect its uartlog.

    scripts/fpga_submit.py --backend u250 --elf bench/ubench/ub_all.riscv \
        --hw-config alveo_u250_firesim-dual-rocket-saturn-gemmini-no-nic-l2-llc4mb-ddr3 \
        --tag F1_ub_all_dual --timeout 900 [--priority 5]

Writes runs/fpga/<tag>/{uartlog, meta.json, stdout.log}. Blocks until the job is terminal.

Backends
  u250  local Alveo U250 on garden via /opt/firesim-queue (runworkload-full: the daemon owns
        kill -> infrasetup (reprogram) -> runworkload -> kill for EVERY job, under the FPGA lock,
        so a runworkload is never chained off a stale infrasetup). Uses the chipyard tree
        /scratch2/dima/chipyard-fsim and its workload `spike-timing-cal` (bootbinary staged per job)
        and an immutable one-entry HWDB artifact from fpga/hwdb/<hw-config>.
  f2    placeholder for AWS F2 via `fq` on `ssh fsmgr` (deploy/fpga_queue). Not implemented on purpose:
        F2 runs need explicit approval (instances bill). Implement F2Backend.submit/collect with the
        same contract (returns uartlog path + meta) when approved.
"""
import argparse, hashlib, json, os, pathlib, re, shutil, sqlite3, subprocess, sys, time

ROOT = pathlib.Path("/scratch2/dima/rose_eval_rerun/fpga")
HWDB = pathlib.Path("/scratch/dima/modelblaster_rewrite/fpga/hwdb")


def md5(p):
    return hashlib.md5(pathlib.Path(p).read_bytes()).hexdigest()


class U250Backend:
    QUEUE = "/opt/firesim-queue/bin/firesim-queue"
    QROOT = pathlib.Path("/scratch/firesim_queue")
    CHIPYARD = "/scratch2/dima/chipyard-fsim"
    WORKLOAD = "spike-timing-cal"
    TERMINAL = {"DONE", "FAILED", "CANCELLED", "TIMEOUT"}

    def submit(self, elf, hw_config, timeout, priority, project):
        hwdb = HWDB / hw_config
        if not hwdb.is_file():
            sys.exit(f"no HWDB artifact {hwdb}; add a one-entry copy of the config_hwdb.yaml entry")
        cmd = [self.QUEUE, "runworkload-full", "--chipyard", self.CHIPYARD, "--workload", self.WORKLOAD,
               "--stage-from", str(pathlib.Path(elf).resolve()), "--hw-config", hw_config,
               "--hwdb-config-artifact", str(hwdb), "--timeout", str(timeout),
               "--priority", str(priority), "--project", project, "--background"]
        # The daemon runs jobs as its own user and overlays the submitter's saved env. A submitted
        # HOME/USER/LOGNAME makes FireSim's ssh to localhost look for keys that user can't read.
        env = {k: v for k, v in os.environ.items() if k not in ("HOME", "USER", "LOGNAME")}
        out = subprocess.run(cmd, capture_output=True, text=True, env=env)
        sys.stdout.write(out.stdout); sys.stderr.write(out.stderr)
        m = re.search(r"job_id=(\d+)", out.stdout)
        if out.returncode != 0 or not m:
            sys.exit(f"submission failed (rc={out.returncode})")
        return int(m.group(1))

    def wait(self, job_id, poll=30):
        db = sqlite3.connect(f"file:{self.QROOT / 'queue.db'}?mode=ro", uri=True)
        last = None
        while True:
            state, phase, rc = db.execute("SELECT state, phase, exit_code FROM jobs WHERE id=?", (job_id,)).fetchone()
            if (state, phase) != last:
                print(f"[fpga_submit] {time.strftime('%H:%M:%S')} job {job_id}: {state}/{phase}", flush=True)
                last = (state, phase)
            if state in self.TERMINAL:
                return state, rc
            time.sleep(poll)

    def collect(self, job_id, outdir):
        wd = self.QROOT / "jobs" / str(job_id)
        logs = sorted(wd.glob(f"deploy_overlay/results-workload/*/{self.WORKLOAD}*/uartlog"))
        for name in ("stdout.log", "stderr.log", "runworkload-full.json"):
            if (wd / name).exists():
                shutil.copy(wd / name, outdir / name)
        if logs:
            shutil.copy(logs[-1], outdir / "uartlog")
            return str(logs[-1])
        live = wd / "simulation" / "sim_slot_0" / "uartlog"   # timeout/teardown fallback
        if live.exists():
            shutil.copy(live, outdir / "uartlog")
            return str(live)
        return None


class F2Backend:
    def submit(self, *a, **k):
        raise NotImplementedError("F2 (fq on ssh fsmgr) backend: not approved yet; see module docstring")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="u250", choices=["u250", "f2"])
    ap.add_argument("--elf", required=True)
    ap.add_argument("--hw-config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--priority", type=int, default=0, choices=[0, 5])   # rose_eval_rerun is lowest priority: 0
    ap.add_argument("--project", default="spike-timing")
    a = ap.parse_args()
    outdir = ROOT / "runs" / a.tag
    outdir.mkdir(parents=True, exist_ok=True)
    be = U250Backend() if a.backend == "u250" else F2Backend()
    t0 = time.time()
    job = be.submit(a.elf, a.hw_config, a.timeout, a.priority, a.project)
    state, rc = be.wait(job)
    log = be.collect(job, outdir)
    meta = {"tag": a.tag, "backend": a.backend, "job_id": job, "state": state, "exit_code": rc,
            "elf": str(pathlib.Path(a.elf).resolve()), "elf_md5": md5(a.elf), "hw_config": a.hw_config,
            "submitted": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)), "wall_s": round(time.time() - t0),
            "uartlog_src": log}
    (outdir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[fpga_submit] {a.tag}: job {job} {state} rc={rc}; uartlog -> {outdir/'uartlog' if log else 'MISSING'}")
    return 0 if state == "DONE" and log else 1


if __name__ == "__main__":
    sys.exit(main())
