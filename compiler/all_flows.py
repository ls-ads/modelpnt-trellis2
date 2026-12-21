"""Compile all denoising towers independently, collecting failure evidence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import adapter


def run(weights, out, attention="standard"):
    out.mkdir(exist_ok=False)
    failures = []
    for index, checkpoint in enumerate(sorted(adapter.FILES, reverse=True)):
        if shutil.disk_usage(out).free < (20 << 30):
            raise RuntimeError("insufficient free space")
        target = out/str(index)
        with (out/f"{index}.log").open("w") as log:
            code = subprocess.call([sys.executable, "-B", "chain.py", weights, target, checkpoint, attention],
                                   stdout=log, stderr=log)
        def read(name, default):
            path = target/name
            return json.loads(path.read_bytes()) if path.is_file() else default
        segments = read("segments.json", [])
        outputs = read("outputs.json", {})
        record = dict(checkpoint=checkpoint, attention=attention, code=code, blocks=sum(s["count"] for s in segments),
                      rejected=[s["first"] for s in segments if s["state"] != "pass"])
        for key in ("native", "onnx", "trt"):
            record[key] = dict(ms=round(sum(s[key] for s in segments), 4),
                               l2=max([s["relative_l2_max"] for s in outputs.get(key, [])], default=None))
        print(json.dumps(record), flush=True)
        if code or record["blocks"] != 30 or not outputs:
            failures.append(checkpoint)
    if failures:
        raise RuntimeError("one or more unqualified flows")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv)>3 else "standard")
