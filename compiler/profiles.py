"""Explicit local builds. Hardware and compiler options are part of artifact identity."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for piece in iter(lambda: src.read(4 << 20), b""):
            h.update(piece)
    return h.hexdigest()


@dataclass(frozen=True)
class Profile:
    batch: int = 1
    precision: str = "fp16"
    gpu: str = "A100"
    sm: int = 80
    level: int = 5
    workspace_mib: int = 4096
    repeats: int = 15
    checkpoint: str = "ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors"
    first: int = 0
    count: int = 1
    tokens: int = 4096
    stage: int = 0
    part: str = "block"
    ort_attention: str = "standard"

    def __post_init__(self):
        if self.ort_attention not in ("standard", "fp16", "fp32"):
            raise ValueError("attention mode")
        if self.part not in ("block", "input", "output", "upsample", "subdivision"):
            raise ValueError("unknown component")
        if not 0 <= self.stage < 4:
            raise ValueError('invalid decoder stage')
        if self.first < 0 or not 1 <= self.count <= 8 or self.first+self.count > 30:
            raise ValueError("invalid block range")
        if not 1 <= self.tokens <= 32768:
            raise ValueError("invalid token count")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("unsupported precision")
        if self.batch not in (1, 2, 4, 8, 16, 32):
            raise ValueError("unsupported tensor batch")
        if not 0 <= self.level <= 5 or not 256 <= self.workspace_mib <= 32768:
            raise ValueError("builder limits")
        if not self.gpu.strip() or self.sm < 70 or not 3 <= self.repeats <= 1000:
            raise ValueError("device or repetitions")
        if self.precision == "bf16" and self.sm < 80:
            raise ValueError("BF16 requires Ampere or newer")

    def verify(self, name, major, minor):
        if self.gpu not in name.replace("-", " ").split() or 10*major+minor != self.sm:
            raise ValueError("wrong GPU for this profile")

    def cache_key(self, torch, version):
        import subprocess
        gpu = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"],
            text=True).strip()
        key = [gpu, torch.version.cuda, version, self.precision, self.level, self.workspace_mib,
               self.sm, self.tokens, self.batch, self.count, self.stage, self.part, self.checkpoint]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()

    def identity(self, facts):
        data = json.dumps([asdict(self), facts], sort_keys=True, allow_nan=False)
        return hashlib.sha256(data.encode()).hexdigest()


def verify_file(path, expected):
    if len(expected) != 64 or digest(path) != expected:
        raise ValueError("unexpected artifact digest")
    return path
