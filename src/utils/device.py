"""Device management untuk CUDA/CPU."""
from __future__ import annotations

import os
from typing import Literal

from .logging import get_logger

log = get_logger("device")

DeviceType = Literal["cuda", "cpu"]

_DEVICE_INFO = None


class DeviceInfo:
    """Informasi device yang digunakan untuk komputasi."""
    
    def __init__(self, device_type: DeviceType, cuda_available: bool, cuda_device_id: int = 0):
        self.type = device_type
        self.cuda_available = cuda_available
        self.cuda_device_id = cuda_device_id
        
    def is_cuda(self) -> bool:
        return self.type == "cuda"
    
    def is_cpu(self) -> bool:
        return self.type == "cpu"
    
    def __str__(self) -> str:
        if self.is_cuda():
            return f"cuda:{self.cuda_device_id}"
        return "cpu"
    
    def __repr__(self) -> str:
        if self.is_cuda():
            return f"DeviceInfo(cuda:{self.cuda_device_id})"
        return "DeviceInfo(cpu)"


def _check_cuda_available() -> bool:
    """Cek apakah CUDA tersedia."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        pass
    
    try:
        import cupy as cp
        # Test if we can actually create a cuda array
        _ = cp.array([1, 2, 3])
        return True
    except (ImportError, Exception):
        pass
    
    return False


def setup_device(cfg: dict) -> DeviceInfo:
    """
    Setup device berdasarkan konfigurasi.
    
    Args:
        cfg: Dictionary konfigurasi yang berisi bagian 'device'
        
    Returns:
        DeviceInfo object
        
    Raises:
        RuntimeError: Jika diminta cuda tapi tidak tersedia
    """
    global _DEVICE_INFO
    
    if _DEVICE_INFO is not None:
        return _DEVICE_INFO
    
    dev_cfg = cfg.get("device", {})
    device_type = dev_cfg.get("type", "auto")
    cuda_device_id = int(dev_cfg.get("cuda_device_id", 0))
    
    cuda_available = _check_cuda_available()
    
    # Tentukan device yang akan digunakan
    if device_type == "cpu":
        final_device = "cpu"
        log.info("Device: CPU (dipaksa dari konfigurasi)")
    elif device_type == "cuda":
        if not cuda_available:
            raise RuntimeError(
                "CUDA diminta di konfigurasi (device.type=cuda) tapi tidak tersedia. "
                "Install PyTorch dengan CUDA atau CuPy, atau ubah device.type menjadi 'cpu' atau 'auto'."
            )
        final_device = "cuda"
        log.info("Device: CUDA:%d (dipaksa dari konfigurasi)", cuda_device_id)
    else:  # auto
        if cuda_available:
            final_device = "cuda"
            log.info("Device: CUDA:%d (auto-detected)", cuda_device_id)
        else:
            final_device = "cpu"
            log.info("Device: CPU (CUDA tidak tersedia, fallback ke CPU)")
    
    # Set environment variables untuk CUDA
    if final_device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device_id)
        # Coba set CuPy device jika tersedia
        try:
            import cupy as cp
            cp.cuda.Device(cuda_device_id).use()
        except ImportError:
            pass
    
    _DEVICE_INFO = DeviceInfo(final_device, cuda_available, cuda_device_id)
    return _DEVICE_INFO


def get_device() -> DeviceInfo:
    """Dapatkan device info yang sudah disetup."""
    if _DEVICE_INFO is None:
        raise RuntimeError("Device belum disetup. Panggil setup_device(cfg) terlebih dahulu.")
    return _DEVICE_INFO


def reset_device() -> None:
    """Reset device info (untuk testing)."""
    global _DEVICE_INFO
    _DEVICE_INFO = None
