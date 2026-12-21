"""Validate cached builds, then reuse measured tactics for adjacent layers."""
import json
from pathlib import Path
import subprocess
import sys

import adapter
import sparse


def sweep(weights, out):
    out.mkdir(exist_ok=False)

    def run(name, **opts):
        args = [sys.executable, "-B", "build.py", "--weights", weights, "--out", out]
        for key, value in opts.items():
            args.extend(["--"+key, str(value)])
        before = set(out.glob("*/report.json"))
        with (out/"runs.log").open("a") as log:
            rc = subprocess.call(args, stdout=log, stderr=log)
        files = set(out.glob("*/report.json"))-before
        r = json.loads(files.pop().read_bytes()) if len(files)==1 else {}
        trt = r.get("trt", {})
        summary = [name, rc, r.get("state", "interrupted"), trt.get("cache_hit"),
                   round(trt.get("build_s", 0), 2)]
        for key in ("native", "onnx", "trt"):
            info = r.get(key, {})
            errors = [score["relative_l2_max"] for score in info.get("parity", [])]
            summary.extend([info.get("state", key), round(info.get("cuda_median_ms", 0), 4),
                            round(max(errors, default=-1), 6)])
        with (out/"summary.jsonl").open("a") as log:
            print(json.dumps(summary), file=log)
        print(json.dumps(summary), flush=True)
        return rc == 0 and r.get("state") == "pass"

    failed = []
    for i, path in enumerate(sparse.FILES):
        if not run(f"decoder-{i}", checkpoint=path, stage=2, tokens=1024, precision="fp16", level=3):
            failed.append(path)
    for i, path in enumerate(sorted(adapter.FILES, reverse=True)):
        for first in (0, 1):
            if not run(f"flow-{i}-{first}", checkpoint=path, first=first, precision="bf16", level=3):
                failed.append(path)
                break
    if failed:
        raise RuntimeError("one or more rejected profiles")


if __name__ == "__main__":
    sweep(Path(sys.argv[1]), Path(sys.argv[2]))
