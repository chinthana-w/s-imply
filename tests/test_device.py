"""Device selection, embed-device env, and MPS compatibility helpers."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.ml.device import (
    accelerator_available,
    embed_device_from_env,
    is_accelerator,
    mps_available,
    resolve_device_name,
    resolve_torch_device,
    sanitize_tensor_for_device,
    to_device_with_fallback,
)


def _patch_backends(monkeypatch, *, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr("src.ml.device.mps_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_auto_device_preference_order(monkeypatch, cuda, mps, expected):
    _patch_backends(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device_name("auto") == expected
    assert resolve_device_name(None) == expected
    assert resolve_torch_device("auto").type == expected


def test_explicit_cpu_override_wins_over_accelerators(monkeypatch):
    _patch_backends(monkeypatch, cuda=True, mps=True)
    assert resolve_device_name("cpu") == "cpu"
    assert resolve_torch_device("cpu").type == "cpu"


def test_explicit_cuda_override(monkeypatch):
    _patch_backends(monkeypatch, cuda=True, mps=True)
    assert resolve_device_name("cuda") == "cuda"
    assert resolve_device_name("cuda:0") == "cuda:0"


def test_explicit_cuda_unavailable_raises(monkeypatch):
    _patch_backends(monkeypatch, cuda=False, mps=True)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device_name("cuda")


def test_explicit_mps_override(monkeypatch):
    _patch_backends(monkeypatch, cuda=False, mps=True)
    assert resolve_device_name("mps") == "mps"


def test_explicit_mps_unavailable_raises(monkeypatch):
    _patch_backends(monkeypatch, cuda=False, mps=False)
    with pytest.raises(RuntimeError, match="MPS"):
        resolve_device_name("mps")


def test_unknown_device_raises():
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device_name("tpu")


@pytest.mark.parametrize(
    ("env_value", "cuda", "mps", "expected"),
    [
        ("", True, True, "cuda"),
        ("", False, True, "mps"),
        ("", False, False, "cpu"),
        ("auto", False, True, "mps"),
        ("cpu", True, True, "cpu"),
        ("cuda", True, False, "cuda"),
        ("mps", False, True, "mps"),
    ],
)
def test_embed_device_env(monkeypatch, env_value, cuda, mps, expected):
    _patch_backends(monkeypatch, cuda=cuda, mps=mps)
    if env_value:
        monkeypatch.setenv("S_IMPLY_EMBED_DEVICE", env_value)
    else:
        monkeypatch.delenv("S_IMPLY_EMBED_DEVICE", raising=False)
    assert embed_device_from_env().type == expected.split(":")[0]


def test_embed_device_env_rejects_unavailable_mps(monkeypatch):
    _patch_backends(monkeypatch, cuda=False, mps=False)
    monkeypatch.setenv("S_IMPLY_EMBED_DEVICE", "mps")
    with pytest.raises(RuntimeError, match="MPS"):
        embed_device_from_env()


def test_sanitize_float64_for_mps():
    tensor = torch.ones(2, dtype=torch.float64)
    sanitized = sanitize_tensor_for_device(tensor, torch.device("mps"))
    assert sanitized.dtype == torch.float32
    unchanged = sanitize_tensor_for_device(tensor, torch.device("cpu"))
    assert unchanged.dtype == torch.float64
    cuda_kept = sanitize_tensor_for_device(tensor, torch.device("cuda"))
    assert cuda_kept.dtype == torch.float64


def test_is_accelerator_cpu_cuda_mps():
    assert is_accelerator(torch.device("cpu")) is False
    assert is_accelerator(torch.device("cuda")) is True
    assert is_accelerator(torch.device("mps")) is True
    assert accelerator_available.__doc__


def test_to_device_with_fallback_cpu_noop():
    module = nn.Linear(2, 2)
    moved, device = to_device_with_fallback(module, torch.device("cpu"))
    assert device.type == "cpu"
    assert next(moved.parameters()).device.type == "cpu"


def test_to_device_with_fallback_mps_runtime_error(monkeypatch):
    module = nn.Linear(2, 2)
    original_to = nn.Module.to

    def _maybe_boom(self, *args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        target_name = str(getattr(target, "type", target))
        if target_name.startswith("mps"):
            raise RuntimeError("MPS backend out of memory")
        return original_to(self, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "to", _maybe_boom)
    moved, device = to_device_with_fallback(module, torch.device("mps"))
    assert device.type == "cpu"
    assert next(moved.parameters()).device.type == "cpu"


def test_real_mps_forward_or_skip():
    if not mps_available():
        pytest.skip("MPS is not available on this host")
    device = torch.device("mps")
    module = nn.Linear(4, 2).to(device)
    output = module(torch.randn(3, 4, device=device))
    assert output.device.type == "mps"
    assert output.dtype == torch.float32
