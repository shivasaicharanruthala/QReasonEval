"""Print what this machine can run. Safe to run anywhere; never fails hard."""
import importlib
import os
import platform
import shutil
import sys


def ver(mod):
    try:
        return importlib.import_module(mod).__version__
    except Exception as e:  # noqa: BLE001
        return f"not available ({type(e).__name__})"


print(f"python        {sys.version.split()[0]} on {platform.platform()}")
for m in ("torch", "transformers", "accelerate", "datasets", "vllm"):
    print(f"{m:<13} {ver(m)}")

try:
    import torch

    hip = getattr(torch.version, "hip", None)
    print(f"torch build   {'ROCm ' + hip if hip else ('CUDA ' + str(torch.version.cuda) if torch.version.cuda else 'CPU only')}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"gpu {i}         {p.name}, {p.total_memory / 2**30:.1f} GiB")
        x = torch.randn(256, 256, device="cuda")
        print(f"gpu matmul    ok ({(x @ x).sum().item():.1f})")
    else:
        print("gpu           none visible (CPU mode)")
    print(f"cpu threads   {torch.get_num_threads()}")
except Exception as e:  # noqa: BLE001
    print(f"torch check failed: {e}")

try:
    with open("/proc/meminfo") as f:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in f}
    print(f"ram           {mem['MemTotal'] / 2**20:.1f} GiB total, {mem['MemAvailable'] / 2**20:.1f} GiB available")
except OSError:
    pass

hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.makedirs(hf_home, exist_ok=True)
print(f"HF_HOME       {hf_home} ({shutil.disk_usage(hf_home).free / 2**30:.0f} GiB free)")
