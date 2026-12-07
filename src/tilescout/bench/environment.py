"""Device and software environment metadata."""

import subprocess
from functools import lru_cache


@lru_cache(maxsize=1)
def driver_version():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def environment(device=None):
    import torch
    import triton

    gpu = torch.cuda.get_device_properties(device)
    return dict(gpu=gpu.name, capability=[gpu.major, gpu.minor], sms=gpu.multi_processor_count,
                memory=gpu.total_memory, torch=str(torch.__version__), triton=triton.__version__,
                cuda=torch.version.cuda, driver=driver_version())
