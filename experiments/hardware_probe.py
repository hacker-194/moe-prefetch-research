#!/usr/bin/env python3
"""Hardware probe for NVMe offloading experiments.

Captures complete hardware/environment metadata before every run:
- CPU model, governor, topology
- Total/available RAM
- GPU (if any)
- NVMe device model, firmware, PCIe link speed/width
- Filesystem, kernel version
- SSD SMART/temperature if accessible
"""

import json
import platform
import subprocess
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


def run_cmd(cmd: list, capture=True) -> str:
    """Run command and return stdout or empty string on failure."""
    try:
        result = subprocess.run(cmd, capture_output=capture, text=True, timeout=5)
        return result.stdout.strip() if capture else ""
    except Exception:
        return ""


def get_cpu_info() -> Dict[str, Any]:
    """Get detailed CPU information."""
    info = {}
    info["model_name"] = run_cmd(["lscpu"]).split("Model name:")[-1].split("\n")[0].strip() if "Model name:" in run_cmd(["lscpu"]) else "unknown"
    info["architecture"] = platform.machine()
    info["cpu_count"] = os.cpu_count()
    info["cpu_freq_max"] = run_cmd(["cat", "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"])
    info["cpu_freq_min"] = run_cmd(["cat", "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq"])
    # CPU governor
    gov = run_cmd(["cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"])
    info["governor"] = gov if gov else "unknown"
    # Check for turbo
    info["turbo_available"] = run_cmd(["cat", "/sys/devices/system/cpu/intel_pstate/no_turbo"]) == "0"
    return info


def get_memory_info() -> Dict[str, Any]:
    """Get memory information."""
    info = {}
    meminfo = run_cmd(["cat", "/proc/meminfo"])
    for line in meminfo.split("\n"):
        if ":" in line:
            key, val = line.split(":", 1)
            info[key.strip().lower()] = val.strip()
    # Also get free -h output
    info["free_human"] = run_cmd(["free", "-h"])
    return info


def get_gpu_info() -> Dict[str, Any]:
    """Get GPU information."""
    info = {"available": False}
    # Check for NVIDIA
    nvidia_smi = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if nvidia_smi:
        info["available"] = True
        info["nvidia_smi"] = nvidia_smi
    # Check for AMD
    rocm_smi = run_cmd(["rocm-smi", "--showproductname"])
    if rocm_smi:
        info["rocm_smi"] = rocm_smi
    return info


def get_nvme_info(device: str = "/dev/nvme0n1") -> Dict[str, Any]:
    """Get detailed NVMe device information."""
    info = {"device": device}

    # Basic device info from sysfs
    nvme_path = f"/sys/class/nvme/{os.path.basename(device).rstrip('0123456789')}"
    if not os.path.exists(nvme_path):
        # Try finding the nvme controller
        for d in os.listdir("/sys/class/nvme/"):
            if d.startswith("nvme") and not d.endswith("n1"):
                nvme_path = f"/sys/class/nvme/{d}"
                break

    # Model, firmware, serial
    for attr in ["model", "firmware_rev", "serial"]:
        path = os.path.join(nvme_path, attr)
        if os.path.exists(path):
            info[attr] = run_cmd(["cat", path])

    # PCIe link info
    pcie_path = os.path.join(nvme_path, "device")
    for attr in ["current_link_speed", "current_link_width", "max_link_speed", "max_link_width"]:
        path = os.path.join(pcie_path, attr)
        if os.path.exists(path):
            info[attr] = run_cmd(["cat", path])

    # Queue parameters
    queue_path = f"/sys/block/{os.path.basename(device)}/queue"
    for attr in ["nr_requests", "max_sectors_kb", "scheduler", "read_ahead_kb", "max_hw_sectors_kb"]:
        path = os.path.join(queue_path, attr)
        if os.path.exists(path):
            info[attr] = run_cmd(["cat", path])

    # NVMe identify controller (requires nvme-cli)
    id_ctrl = run_cmd(["nvme", "id-ctrl", device])
    if id_ctrl:
        info["id_ctrl_raw"] = id_ctrl

    # NVMe smart log
    smart = run_cmd(["nvme", "smart-log", device])
    if smart:
        info["smart_log_raw"] = smart

    return info


def get_filesystem_info(device: str = "/dev/nvme0n1") -> Dict[str, Any]:
    """Get filesystem information for the device."""
    info = {}
    # Find mount point
    mounts = run_cmd(["findmnt", "-n", "-o", "TARGET,FSTYPE", device])
    if mounts:
        for line in mounts.split("\n"):
            parts = line.split()
            if len(parts) >= 2:
                info["mount_point"] = parts[0]
                info["fstype"] = parts[1]
                break
    # df output
    df = run_cmd(["df", "-h", device])
    info["df"] = df
    return info


def get_kernel_info() -> Dict[str, Any]:
    """Get kernel and OS information."""
    info = {}
    info["kernel_version"] = platform.release()
    info["kernel_build"] = platform.version()
    info["os"] = platform.system()
    info["distro"] = run_cmd(["lsb_release", "-ds"]) or run_cmd(["cat", "/etc/os-release"])
    return info


def get_python_env() -> Dict[str, Any]:
    """Get Python and key library versions."""
    info = {}
    info["python_version"] = platform.python_version()
    info["python_implementation"] = platform.python_implementation()
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["torch_cuda_version"] = torch.version.cuda
            info["torch_gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch_version"] = "not installed"
    try:
        import numpy
        info["numpy_version"] = numpy.__version__
    except ImportError:
        info["numpy_version"] = "not installed"
    return info


def get_io_uring_support() -> Dict[str, Any]:
    """Check io_uring support in kernel and userspace."""
    info = {}
    info["kernel_supports_uring"] = os.path.exists("/sys/kernel/debug/tracing/events/io_uring")
    info["liburing_available"] = False
    info["liburing_version"] = "unknown"
    try:
        import ctypes
        lib = ctypes.CDLL("liburing.so.2")
        info["liburing_available"] = True
        # Try to get version
        try:
            version_func = lib.io_uring_version
            version_func.restype = ctypes.c_uint32
            version = version_func()
            info["liburing_version"] = f"{(version >> 16) & 0xFF}.{version & 0xFFFF}"
        except Exception:
            pass
    except Exception as e:
        info["liburing_error"] = str(e)
    return info


def main():
    """Run complete hardware probe and save results."""
    print("Running hardware probe...")

    probe = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "hostname": platform.node(),
        "cpu": get_cpu_info(),
        "memory": get_memory_info(),
        "gpu": get_gpu_info(),
        "nvme": get_nvme_info(),
        "filesystem": get_filesystem_info(),
        "kernel": get_kernel_info(),
        "python_env": get_python_env(),
        "io_uring": get_io_uring_support(),
    }

    # Save to JSON
    output_dir = Path("results/hardware_probe")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"hardware_probe_{timestamp}.json"

    with open(output_file, "w") as f:
        json.dump(probe, f, indent=2)

    print(f"Hardware probe saved to {output_file}")
    print(json.dumps(probe, indent=2))

    return probe


if __name__ == "__main__":
    main()