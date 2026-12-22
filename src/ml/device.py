"""Device selection for CUDA, Apple Metal (MPS), and CPU.

Preference order for automatic selection is CUDA, then MPS, then CPU.
Explicit overrides are honored and raise if the requested accelerator is
missing. MPS does not support float64 tensors, so helpers cast those to
float32 before a device move.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple, Union

import torch
from torch import nn

DeviceLike = Union[str, torch.device, None]


def mps_available() -> bool:
    """Return True when this PyTorch build can use Apple Metal Performance Shaders."""
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    try:
        built = bool(backend.is_built()) if hasattr(backend, "is_built") else True
        return built and bool(backend.is_available())
    except Exception:
        return False


def cuda_available() -> bool:
    """Return True when a CUDA device is visible to PyTorch."""
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def accelerator_available() -> bool:
    """Return True when CUDA or MPS can be used."""
    return cuda_available() or mps_available()


def is_accelerator(device: DeviceLike) -> bool:
    """Return True for CUDA or MPS devices."""
    resolved = device if isinstance(device, torch.device) else torch.device(str(device))
    return resolved.type in {"cuda", "mps"}


def resolve_device_name(requested: DeviceLike = "auto") -> str:
    """Resolve a device name with CUDA > MPS > CPU preference.

    ``requested`` may be ``None``, ``auto``, ``cpu``, ``cuda``, ``cuda:N``,
    or ``mps``. Explicit accelerator requests raise ``RuntimeError`` when
    that backend is unavailable.
    """
    if requested is None:
        name = "auto"
    elif isinstance(requested, torch.device):
        name = str(requested)
    else:
        name = str(requested).strip().lower()
    if name in {"", "auto"}:
        if cuda_available():
            return "cuda"
        if mps_available():
            return "mps"
        return "cpu"
    if name == "cpu":
        return "cpu"
    if name == "mps":
        if not mps_available():
            raise RuntimeError("MPS was requested, but torch.backends.mps is not available")
        return "mps"
    if name == "cuda" or name.startswith("cuda:"):
        if not cuda_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
        return name
    raise ValueError(f"Unsupported device {requested!r}. Use auto, cpu, cuda, cuda:N, or mps.")


def resolve_torch_device(requested: DeviceLike = "auto") -> torch.device:
    """Return a ``torch.device`` for ``requested``."""
    return torch.device(resolve_device_name(requested))


def embed_device_from_env() -> torch.device:
    """Resolve DeepGate embedding device from ``S_IMPLY_EMBED_DEVICE``.

    Unset or ``auto`` uses CUDA, then MPS, then CPU. Explicit ``cpu``,
    ``cuda``, and ``mps`` are honored.
    """
    raw = os.environ.get("S_IMPLY_EMBED_DEVICE", "").strip()
    if not raw:
        return resolve_torch_device("auto")
    return resolve_torch_device(raw)


def sanitize_tensor_for_device(tensor: torch.Tensor, device: DeviceLike) -> torch.Tensor:
    """Cast float64 tensors to float32 when the target device is MPS."""
    resolved = device if isinstance(device, torch.device) else torch.device(str(device))
    if resolved.type == "mps" and tensor.dtype == torch.float64:
        return tensor.float()
    return tensor


def move_tensor(
    tensor: torch.Tensor, device: DeviceLike, non_blocking: bool = False
) -> torch.Tensor:
    """Move a tensor to ``device``, casting float64 on MPS first."""
    resolved = resolve_torch_device(device) if not isinstance(device, torch.device) else device
    prepared = sanitize_tensor_for_device(tensor, resolved)
    return prepared.to(resolved, non_blocking=non_blocking)


def to_device_with_fallback(
    module: nn.Module,
    device: DeviceLike,
) -> Tuple[nn.Module, torch.device]:
    """Move ``module`` to ``device``, falling back to CPU if MPS rejects the move."""
    resolved = device if isinstance(device, torch.device) else resolve_torch_device(device)
    try:
        return module.to(resolved), resolved
    except Exception as exc:
        if resolved.type != "mps":
            raise
        print(f"[device] MPS move failed ({exc}); falling back to CPU.")
        cpu = torch.device("cpu")
        return module.to(cpu), cpu


def probe_device(device: DeviceLike) -> torch.device:
    """Return ``device`` if a tiny tensor can be created there, else CPU for MPS."""
    resolved = device if isinstance(device, torch.device) else resolve_torch_device(device)
    if resolved.type != "mps":
        return resolved
    try:
        torch.zeros(1, device=resolved)
        return resolved
    except Exception as exc:
        print(f"[device] MPS probe failed ({exc}); falling back to CPU.")
        return torch.device("cpu")


def autocast_device_type(device: DeviceLike) -> Optional[str]:
    """Return the autocast device type for CUDA. MPS/CPU training stays in float32."""
    resolved = device if isinstance(device, torch.device) else torch.device(str(device))
    if resolved.type == "cuda":
        return "cuda"
    return None
