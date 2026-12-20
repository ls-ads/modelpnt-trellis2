"""BATCH-049. Fixed host probe for the opt-in CUDA 12.4 wheel pilot."""

import ctypes
import json
import platform
import re
import subprocess


def compatible(driver, api, capability):
    # NVIDIA CUDA 12.4 Update 1, Linux x86_64, release notes table 3.
    if not re.fullmatch(r"[0-9]{3}\.[0-9]{1,4}(?:\.[0-9]{1,4})?", driver):
        return False
    version = tuple(map(int, driver.split(".")))
    return (version >= (550, 54, 15) and type(api) is int and api >= 12040
            and capability == "8.9")


def probe():
    card = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
         "--format=csv,noheader", "-i", "0"], timeout=15).decode()
    gpu, driver, capability = (field.strip() for field in card.split(","))
    library = ctypes.CDLL("libcuda.so.1")
    version = ctypes.c_int()
    if library.cuInit(0) != 0 or library.cuDriverGetVersion(ctypes.byref(version)) != 0:
        raise RuntimeError("CUDA driver unavailable")
    return dict(gpu=gpu, driver=driver, arch=platform.machine(), libc=list(platform.libc_ver()),
                driver_api=version.value, qualified=compatible(driver, version.value, capability))


def qualify(target, archived_driver):
    host = probe()
    if (not host["qualified"] or host["arch"] != "x86_64" or target["cuda"] != "12.4"
            or target["cc"] != [8, 9] or target["torch"] != "2.6.0+cu124"
            or any(host[key] != target[key] for key in ("driver", "gpu", "libc"))
            or not re.fullmatch(r"[0-9]{3}\.[0-9]{1,4}(?:\.[0-9]{1,4})?", archived_driver)):
        raise ValueError("unsupported CUDA 12.4 host")
    return dict(policy="cuda124", archive_driver=archived_driver,
                runtime_driver=host["driver"], driver_api=host["driver_api"])
