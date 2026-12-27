from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = ("data", "outputs", ".git")
FORBIDDEN_NAMES = ("fs369", "fs437", "group_days")


def _cell(cell_type: str, source: list[str]) -> dict:
    base = {"cell_type": cell_type, "metadata": {}, "source": source}
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def build_notebook(drive_dir: str) -> dict:
    run_helper = [
        "import os, subprocess, sys\n",
        "def run_stream(cmd):\n",
        "    env = os.environ | {'PYTHONPATH': '/content/biocomputing/src', 'TRITON_CACHE_DIR': '/tmp/triton', 'PYTHONUNBUFFERED': '1'}\n",
        "    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n",
        "    for line in p.stdout:\n",
        "        sys.stdout.write(line)\n",
        "        sys.stdout.flush()\n",
        "    rc = p.wait()\n",
        "    if rc != 0:\n",
        "        raise subprocess.CalledProcessError(rc, cmd)\n",
    ]
    cells = [
        _cell("markdown", [
            "# Track V v3 Experiments — Colab Pro Parallel Runner (Exp 3, Exp 3B, Exp 5)\n",
            "Self-contained GPU runner using frozen `OrganoidV2` (`b2_a6_mid` + `rev_mir_05`). All jobs flush atomically to Google Drive for disconnect-proof resume.\n",
        ]),
        _cell("code", [
            "import os, subprocess, torch, triton\n",
            "from pathlib import Path\n",
            "from google.colab import drive\n",
            "drive.mount('/content/drive')\n",
            f"DRIVE_DIR = '{drive_dir}'\n",
            "os.makedirs(DRIVE_DIR, exist_ok=True)\n",
            "TAR_PATH = f'{DRIVE_DIR}/biocomputing_v3_colab.tar.gz'\n",
            "assert os.path.exists(TAR_PATH), f'Missing {TAR_PATH}'\n",
            "os.makedirs('/content/biocomputing', exist_ok=True)\n",
            "subprocess.run(['tar', '-xzf', TAR_PATH, '-C', '/content/biocomputing'], check=True)\n",
            "os.environ['PYTHONPATH'] = '/content/biocomputing/src'\n",
            "os.environ['TRITON_CACHE_DIR'] = '/tmp/triton'\n",
            "commit = Path('/content/biocomputing/scripts/_bundle_commit.txt').read_text().strip()\n",
            "print('Bundle commit:', commit)\n",
            "print('GPU:', torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))\n",
            "print('vCPUs:', os.cpu_count(), 'torch:', torch.__version__, 'cuda:', torch.version.cuda, 'triton:', triton.__version__)\n",
        ]),
        _cell("code", run_helper + [
            "run_stream(['python3', '/content/biocomputing/scripts/bench_v3_dev.py', '--sim-s', '30', '--plastic', '--workers', '4', '6', '8'])\n",
        ]),
        _cell("code", run_helper + [
            f"DRIVE_DIR = '{drive_dir}'\n",
            "WORKERS = '6'\n",
            "run_stream(['python3', '/content/biocomputing/scripts/exp3_endurance_v3.py', '--mode', '60m', '--workers', WORKERS, '--out', f'{DRIVE_DIR}/exp3_endurance'])\n",
        ]),
        _cell("code", run_helper + [
            f"DRIVE_DIR = '{drive_dir}'\n",
            "WORKERS = '6'\n",
            "run_stream(['python3', '/content/biocomputing/scripts/exp3_endurance_v3.py', '--mode', '180m', '--workers', WORKERS, '--out', f'{DRIVE_DIR}/exp3_endurance'])\n",
        ]),
        _cell("code", run_helper + [
            f"DRIVE_DIR = '{drive_dir}'\n",
            "WORKERS = '6'\n",
            "run_stream(['python3', '/content/biocomputing/scripts/exp5_reversal_v3.py', '--workers', WORKERS, '--out', f'{DRIVE_DIR}/exp5_reversal'])\n",
        ]),
        _cell("code", [
            "import subprocess\n",
            f"DRIVE_DIR = '{drive_dir}'\n",
            "subprocess.run(['tar', '-czf', f'{DRIVE_DIR}/colab_v3_results.tar.gz', '-C', DRIVE_DIR, 'exp3_endurance', 'exp5_reversal'], check=True)\n",
            "print('Archived results to', f'{DRIVE_DIR}/colab_v3_results.tar.gz')\n",
        ]),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def pack_bundle(out_dir: Path, drive_dir: str) -> tuple[Path, Path, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = out_dir / "biocomputing_v3_colab.tar.gz"
    nb_path = out_dir / "run_v3_colab.ipynb"
    added = []
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted((ROOT / "src" / "biocompute").rglob("*.py")):
            rel = p.relative_to(ROOT)
            if "__pycache__" in rel.parts:
                continue
            tf.add(p, arcname=str(rel))
            added.append(str(rel))
        for p in sorted((ROOT / "scripts").glob("*.py")):
            rel = p.relative_to(ROOT)
            tf.add(p, arcname=str(rel))
            added.append(str(rel))
        pyproj = ROOT / "pyproject.toml"
        tf.add(pyproj, arcname="pyproject.toml")
        added.append("pyproject.toml")
        commit = "bundle"
        try:
            out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                commit = out.stdout.strip()
        except Exception:
            pass
        raw = (commit + "\n").encode()
        ti = tarfile.TarInfo("scripts/_bundle_commit.txt")
        ti.size = len(raw)
        tf.addfile(ti, io.BytesIO(raw))
        added.append("scripts/_bundle_commit.txt")

    for member in added:
        parts = Path(member).parts
        if any(d in parts for d in FORBIDDEN_DIRS) or any(f in member.lower() for f in FORBIDDEN_NAMES):
            raise RuntimeError(f"forbidden file in colab bundle: {member}")

    nb_path.write_text(json.dumps(build_notebook(drive_dir), indent=1))
    return tar_path, nb_path, len(added)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/colab_v3")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/organoid_v3")
    a = ap.parse_args()
    tar_p, nb_p, n = pack_bundle(Path(a.out), a.drive_dir)
    print(json.dumps({
        "tarball": str(tar_p),
        "tarball_kb": round(tar_p.stat().st_size / 1024.0, 1),
        "notebook": str(nb_p),
        "files_packed": n,
    }, indent=1))


if __name__ == "__main__":
    main()
