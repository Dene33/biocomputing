from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_v2 as S1
import v3_common as V3


def _bench_worker(job: tuple) -> dict:
    idx, sim_s, plastic, seed = job
    torch.set_num_threads(4)
    dev, _ = V3.build_dev_v3(V3.ARM_PARAMS, seed, 2.0, 1000.0, {})
    c = dev.culture
    if plastic:
        targets = torch.full((c.n,), 0.08, dtype=torch.float32, device=c.device)
        c.plasticity = V3.make_v3_rules(V3.PLAST_BASE, c, targets)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    n_steps = max(1, int(round(sim_s)))
    for _ in range(n_steps):
        dev.step(1000.0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.time() - t0
    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    del dev, c
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"idx": idx, "wall_s": round(wall_s, 2), "s_per_sim_s": round(wall_s / n_steps, 3), "vram_mb": vram_mb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-s", type=float, default=30.0)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--plastic", action="store_true")
    a = ap.parse_args()
    prov = V3.runtime_provenance()
    results = []
    for w in a.workers:
        jobs = [(i, a.sim_s, a.plastic, V3.DEV_SEED) for i in range(w)]
        t0 = time.time()
        rows = S1.run_pool(_bench_worker, jobs, w)
        wall = time.time() - t0
        total_sim = w * a.sim_s
        results.append({
            "workers": w,
            "plastic": bool(a.plastic),
            "sim_s_per_worker": a.sim_s,
            "wall_s": round(wall, 2),
            "eff_s_per_sim_s": round(wall / total_sim, 3),
            "max_vram_mb_per_worker": max(r["vram_mb"] for r in rows),
            "per_worker": rows,
        })
    print(json.dumps({"provenance": prov, "seed": V3.DEV_SEED, "benchmarks": results}, indent=1), flush=True)


if __name__ == "__main__":
    main()
