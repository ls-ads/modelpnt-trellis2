"""Dense boundaries, subdivision heads and sparse upsampling stage checks."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

from sparse import FILES


def sweep(weights, out):
    out.mkdir(exist_ok=False)
    failures = []
    for i, checkpoint in enumerate(FILES):
        profiles = [("input", 0), ("output", 3)]
        if i == 0:
            profiles += [("subdivision", stage) for stage in range(4)]
        profiles += [("upsample", stage) for stage in reversed(range(4))]
        for part, stage in profiles:
            if shutil.disk_usage(out).free < 12 << 30:
                raise RuntimeError("insufficient storage")
            tag = f"{i}-{part}-{stage}"
            folder = out/tag
            args = [sys.executable, "-B", "build.py", "--weights", weights, "--out", folder,
                    "--part", part, "--stage", str(stage), "--tokens", "256", "--checkpoint", checkpoint,
                    "--level", "3", "--precision", "fp16"]
            with (out/(tag+".log")).open("w") as log:
                rc = subprocess.call(args, stderr=log, stdout=log)
            reports = list(folder.glob("*/report.json"))
            r = json.loads(reports[0].read_bytes()) if len(reports) == 1 else {}
            row = [tag, rc, r.get("state"), r.get("failed_at"), r.get("error")]
            for runtime in ("onnx", "trt"):
                info = r.get(runtime, {})
                row.extend([info.get("state"), round(info.get("cuda_median_ms", 0), 5),
                            round(max((v["relative_l2_max"] for v in info.get("parity", [])), default=-1), 7)])
            print(json.dumps(row), flush=True)
            if rc:
                failures.append(tag)
    if failures:
        raise RuntimeError("unqualified decoder stages")


if __name__ == "__main__":
    sweep(Path(sys.argv[1]), Path(sys.argv[2]))
