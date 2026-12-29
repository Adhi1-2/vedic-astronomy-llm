"""Hardware detection and automatic Colab training profile selection."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class HardwareInfo:
    platform_name: str
    python_version: str
    cpu_count: int
    ram_gb: float
    disk_free_gb: float
    gpu_available: bool
    gpu_name: str
    gpu_vram_gb: float
    cuda_version: str
    bf16_supported: bool
    mps_available: bool
    recommended_profile: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_ram_gb() -> float:
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError):
        pass
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(out) / (1024**3), 2)
    except Exception:
        return 0.0


def _get_disk_free_gb(path: str = ".") -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 2)


def detect_hardware(disk_path: str = ".") -> HardwareInfo:
    """Detect GPU, VRAM, CUDA, RAM, disk, and select the optimal training profile."""
    gpu_available = False
    gpu_name = "None"
    gpu_vram_gb = 0.0
    cuda_version = "N/A"
    bf16_supported = False
    mps_available = False

    try:
        import torch

        if torch.cuda.is_available():
            gpu_available = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
            cuda_version = str(torch.version.cuda or "unknown")
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_available = True
            gpu_name = "Apple Silicon MPS"
    except ImportError:
        pass

    if gpu_available:
        if gpu_vram_gb >= 35.0:
            profile = "colab_a100_40gb"
            notes = "High-VRAM CUDA GPU detected. Full fine-tuning with BF16 recommended."
        elif gpu_vram_gb >= 20.0:
            profile = "colab_l4_24gb"
            notes = "Mid/high-VRAM CUDA GPU detected. Full fine-tuning or LoRA with BF16 supported."
        else:
            profile = "colab_t4_16gb"
            notes = "Colab T4-class GPU detected. LoRA with FP16/BF16 recommended for fast, stable runs."
    elif mps_available:
        profile = "apple_mps"
        notes = "Apple Silicon MPS detected. Suitable for small sanity checks; use Colab GPU for full runs."
    else:
        profile = "cpu_smoke"
        notes = "No GPU detected (PyTorch/CUDA unavailable). Use Google Colab GPU runtime for training."

    return HardwareInfo(
        platform_name=f"{platform.system()} {platform.machine()}",
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=_get_ram_gb(),
        disk_free_gb=_get_disk_free_gb(disk_path),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        cuda_version=cuda_version,
        bf16_supported=bf16_supported,
        mps_available=mps_available,
        recommended_profile=profile,
        notes=notes,
    )


def select_training_profile(
    training_cfg: dict[str, Any],
    hw: HardwareInfo | None = None,
    override_profile: str | None = None,
) -> dict[str, Any]:
    """Return merged hardware-aware profile dictionary."""
    hw = hw or detect_hardware()
    profiles = training_cfg.get("hardware_profiles", {})
    profile_name = override_profile or hw.recommended_profile
    selected = dict(profiles.get(profile_name, profiles.get("cpu_smoke", {})))
    selected["profile_name"] = profile_name
    selected["hardware"] = hw.to_dict()
    return selected
