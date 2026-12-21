"""Exercise every sparse ConvNeXt weight set with neighboring active sites."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from expand import BLOCKS
from sparse import FILES


def grid(weights, out):
    out.mkdir(exist_ok=False)
    failures = []
    for checkpoint in FILES:
        for stage, total in enumerate(BLOCKS):
            start = time.monotonic()
            summary = []
            for first in range(total):
                if shutil.disk_usage(out).free < 10 << 30:
                    raise RuntimeError("insufficient free space")
                before = set(out.glob("*/report.json"))
                args = [sys.executable, "-B", "build.py", "--out", out, "--weights", weights,
                        "--precision", "fp16", "--checkpoint", checkpoint,
                        "--stage", str(stage), "--first", str(first), "--tokens", "512",
                        "--batch", "2", "--level", "3"]
                with (out/"conv.log").open("a") as log:
                    rc = subprocess.call(args, stdout=log, stderr=log)
                files = set(out.glob("*/report.json"))-before
                r = json.loads(files.pop().read_bytes()) if len(files) == 1 else {}
                if rc or r.get("state") != "pass":
                    failures.append((checkpoint, stage, first))
                summary.append(r)
            row = dict(model=checkpoint.split("/")[1].split("_")[0], stage=stage,
                       tested=total, passed=sum(r.get("state")=="pass" for r in summary),
                       elapsed_s=round(time.monotonic()-start, 2))
            for key in ("onnx", "trt"):
                data = [r.get(key, {}) for r in summary]
                row[key] = dict(ms=round(sum(r.get("cuda_median_ms", 0) for r in data), 5),
                                l2=round(max((p["relative_l2_max"] for r in data
                                              for p in r.get("parity", [])), default=-1), 7))
            print(json.dumps(row), flush=True)
    if failures:
        raise RuntimeError("block tests rejected")


if __name__ == "__main__":
    grid(Path(sys.argv[1]), Path(sys.argv[2]))
