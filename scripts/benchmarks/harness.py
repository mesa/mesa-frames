"""Run the plan: every repetition is a fresh process, in a new random order per round, one at a time.

python harness.py OUT.csv ROUNDS SET      (SET: a name in plan.SETS)
Waits until the rest of the machine is idle, and repeats a measurement that was disturbed.
"""
import csv, json, os, random, statistics, subprocess, sys, time

import psutil
from envs import *
from plan import SETS

LIMIT = 8  # accepted work by other programs, in cores (of 14); the actual value is recorded per run
out, rounds, chosen = sys.argv[1], int(sys.argv[2]), SETS[sys.argv[3]]
FIELDS = "round model source impl python activation n seed steps create_ms step_ms_median step_ms warmup_s import_s mem_model_mb mem_peak_mb calib_ms other_cores plugged waited_s attempt time stats".split()


def cpu_by_process():
    """CPU seconds per running program. The system-wide counters of Windows overstate the load on this CPU."""
    out = {}
    for p in psutil.process_iter():
        try:
            if p.pid not in (0, os.getpid()):
                t = p.cpu_times()
                out[p.pid, p.create_time()] = t.user + t.system
        except psutil.Error:
            pass
    return out


def cores_used(before, since):
    """Cores used by programs that were running before. The benchmark itself starts later, so it isn't counted."""
    after = cpu_by_process()
    return sum(max(0, after[k] - v) for k, v in before.items() if k in after) / (time.perf_counter() - since)


def calibrate():
    """Fixed amount of plain Python work: shows throttling and drift."""
    best = 9e9
    for _ in range(3):
        t = time.perf_counter()
        x = 0
        for i in range(400_000):
            x += i & 7
        best = min(best, time.perf_counter() - t)
    return 1000 * best


def wait_for_idle():
    start = time.time()
    while True:
        b, t = cpu_by_process(), time.perf_counter()
        time.sleep(2)
        cores = cores_used(b, t)
        if cores <= LIMIT:
            return time.time() - start - 2
        print(f"  waiting, other programs use {cores:.1f} cores", flush=True)
        time.sleep(4)


def main():
    done = set()
    if os.path.exists(out):
        done = {(r["round"], r["model"], r["source"], r["impl"], r["python"], r["n"]) for r in csv.DictReader(open(out, encoding="utf-8"))}
    f = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, FIELDS, lineterminator="\n")
    if not os.path.getsize(out):
        w.writeheader()
    for rnd in range(1, rounds + 1):
        cases = list(chosen)
        random.Random(rnd).shuffle(cases)
        for model, source, name, n, steps, py in cases:
            if (str(rnd), model, source, name, py, str(n)) in done:
                continue
            python = LOCKED if py == "3.13" else NEW
            for attempt in range(1, 4):
                waited = wait_for_idle()
                calib = calibrate()
                b, t = cpu_by_process(), time.perf_counter()
                r = subprocess.run([python, "case.py", model, name, str(n), str(steps), str(rnd)], env=environ(source, python), capture_output=True, text=True, encoding="utf-8", timeout=1500)
                wall = time.perf_counter() - t
                other = cores_used(b, t)
                if r.returncode:
                    print("FAILED", model, source, name, n, r.stderr[-600:], flush=True)
                    break
                d = json.loads(r.stdout.strip().splitlines()[-1])
                if other <= LIMIT:
                    break
            if r.returncode or other > LIMIT:  # a disturbed case is left out, a later start of the harness tries it again
                continue
            ms = d["step_ms"]
            w.writerow(dict(
                round=rnd, model=model, source=source, impl=name, python=py, activation=d["activation"], n=n, seed=rnd, steps=steps,
                create_ms=f"{1000 * d['create_s']:.4g}", step_ms_median=f"{statistics.median(ms):.5g}", step_ms=";".join(f"{x:.5g}" for x in ms),
                warmup_s=f"{d['warmup_s']:.3g}", import_s=f"{d['import_s']:.3g}", mem_model_mb=f"{d['mem_model_mb']:.1f}", mem_peak_mb=f"{d['mem_peak_mb']:.1f}",
                calib_ms=f"{calib:.4g}", other_cores=f"{other:.2f}", plugged=psutil.sensors_battery().power_plugged, waited_s=f"{waited:.0f}", attempt=attempt,
                time=time.strftime("%Y-%m-%d %H:%M:%S"), stats=json.dumps(d["stats"]),
            ))
            f.flush()
            print(rnd, model, source, name, n, f"{statistics.median(ms):.4g} ms", f"wall {wall:.0f}s other {other:.1f} waited {waited:.0f} calib {calib:.1f}", flush=True)
    print("ALL DONE", flush=True)


main()
