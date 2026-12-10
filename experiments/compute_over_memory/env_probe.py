#!/usr/bin/env python3
"""Capture full host/device metadata before an experimental run.

Writes one JSON record to results/compute_over_memory/env/. Fields that cannot
be read (e.g. SMART without root) are recorded as {"error": ...} rather than
silently dropped, so the report can state exactly what was not captured.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "compute_over_memory" / "env"
NVME_DEV = Path("/dev/nvme0")
NVME_SYS = Path("/sys/class/nvme/nvme0")


def run(cmd: list[str], timeout: int = 10) -> dict:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {
            "cmd": cmd,
            "returncode": p.returncode,
            "stdout": p.stdout.strip(),
            "stderr": p.stderr.strip(),
        }
    except Exception as e:  # noqa: BLE001 - we record failures as data
        return {"cmd": cmd, "error": f"{type(e).__name__}: {e}"}


def read(path: str) -> dict:
    try:
        return {"path": path, "value": Path(path).read_text().strip()}
    except Exception as e:  # noqa: BLE001
        return {"path": path, "error": f"{type(e).__name__}: {e}"}


def cpu_info() -> dict:
    lscpu = run(["lscpu"])
    model = None
    m = re.search(r"^Model name:\s*(.+)$", lscpu.get("stdout", ""), re.M)
    if m:
        model = m.group(1).strip()
    governors = {}
    freqs = {}
    for cpu in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
        name = cpu.name
        g = cpu / "cpufreq" / "scaling_governor"
        f = cpu / "cpufreq" / "scaling_cur_freq"
        if g.exists():
            governors[name] = g.read_text().strip()
        if f.exists():
            freqs[name] = int(f.read_text().strip())
    return {
        "model": model,
        "lscpu": lscpu,
        "governors": governors,
        "scaling_cur_khz": freqs,
    }


def mem_info() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        out[k] = v.strip()
    out["swap_devices"] = read("/proc/swaps")
    out["loadavg"] = read("/proc/loadavg")
    return out


def gpu_info() -> dict:
    if not shutil.which("nvidia-smi"):
        return {"available": False, "reason": "nvidia-smi not found"}
    q = run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,driver_version,pstate,temperature.gpu,clocks.sm,clocks.mem",
        "--format=csv,noheader",
    ])
    return {"available": q.get("returncode") == 0, "query": q}


def nvme_info() -> dict:
    info = {
        "device": str(NVME_DEV),
        "model": read(str(NVME_SYS / "model")),
        "firmware_rev": read(str(NVME_SYS / "firmware_rev")),
        "serial": read(str(NVME_SYS / "serial")),
        "link": {},
        "smart": run(["nvme", "smart-log", str(NVME_DEV)]),
    }
    dev = NVME_SYS / "device"
    for f in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width"):
        info["link"][f] = read(str(dev / f))
    return info


def fs_info() -> dict:
    return {
        "mount": run(["findmnt", "-no", "FSTYPE,SOURCE,TARGET,OPTIONS", "-T", str(ROOT)]),
        "df": run(["df", "-h", str(ROOT), "/tmp"]),
    }


def thermals() -> dict:
    zones = {}
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        t = z / "temp"
        ty = z / "type"
        if t.exists():
            zones[z.name] = {
                "type": ty.read_text().strip() if ty.exists() else None,
                "temp_millic": t.read_text().strip(),
            }
    return zones


def probe() -> dict:
    return {
        "schema_version": 1,
        "probe_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kernel": platform.release(),
        "distro": run(["lsb_release", "-ds"]).get("stdout"),
        "python": sys.version,
        "cpu": cpu_info(),
        "memory": mem_info(),
        "gpu": gpu_info(),
        "nvme": nvme_info(),
        "filesystem": fs_info(),
        "thermals": thermals(),
        "processes_using_disk": run(["bash", "-lc", "ls -l /proc/*/fd 2>/dev/null | grep -c nvme0n1 || true"]),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rec = probe()
    tag = sys.argv[1] if len(sys.argv) > 1 else "probe"
    out = OUT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}.json"
    out.write_text(json.dumps(rec, indent=2) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
