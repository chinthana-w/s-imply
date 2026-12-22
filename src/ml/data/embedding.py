"""Structural and functional embeddings for reconvergent-path models.

Set ``DEEPGATE_PATH`` or ``DEEPGATE_ROOT`` to a python-deepgate checkout
(https://github.com/zshi0616/python-deepgate). A checkout at
``third_party/python-deepgate`` is used when those variables are unset.
If DeepGate cannot be imported or inference fails, callers receive 128-d
zero embeddings and an identity gate map so the rest of the pipeline still runs.
On-disk caches named ``<circuit>.full.pt`` are loaded when present.
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

import torch

from src.ml.device import embed_device_from_env, to_device_with_fallback
from src.util.aig import bench_to_aig_file
from src.util.io import parse_bench_file

EMBED_DIM = 128
_CACHE_SUFFIX = ".full.pt"


def deepgate_root() -> Optional[str]:
    """Return a DeepGate checkout directory, if one is configured."""
    for key in ("DEEPGATE_PATH", "DEEPGATE_ROOT"):
        value = os.environ.get(key, "").strip()
        if value and os.path.isdir(value):
            return value
    bundled = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "..",
            "third_party",
            "python-deepgate",
        )
    )
    if os.path.isdir(bundled):
        return bundled
    return None


def _cache_candidates(bench_path: str) -> List[str]:
    name = os.path.basename(bench_path) + _CACHE_SUFFIX
    sibling = os.path.join(os.path.dirname(bench_path) or ".", ".deepgate_cache", name)
    parent = os.path.dirname(os.path.abspath(bench_path)) or "."
    rel = os.path.relpath(parent)
    fallback = os.path.join("data", ".deepgate_cache", rel, name)
    return [sibling, fallback]


def embedding_cache_path(bench_path: str) -> str:
    """Writable cache path: ``<bench_dir>/.deepgate_cache/<name>.full.pt``.

    Falls back to ``data/.deepgate_cache/`` when the sibling directory cannot
    be created. This matches ``scripts/build_fault_dataset.py``.
    """
    primary = _cache_candidates(bench_path)[0]
    folder = os.path.dirname(primary)
    try:
        os.makedirs(folder, exist_ok=True)
        return primary
    except OSError:
        fallback = _cache_candidates(bench_path)[1]
        os.makedirs(os.path.dirname(fallback), exist_ok=True)
        return fallback


def _load_cache(path: str):
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"[embed] Ignoring unreadable cache {path}: {exc}")
        return None
    struct = blob.get("struct_emb") if isinstance(blob, dict) else None
    if not isinstance(struct, torch.Tensor):
        return None
    func = blob.get("func_emb")
    if not isinstance(func, torch.Tensor):
        func = torch.zeros_like(struct)
    raw_map = blob.get("gate_mapping") or {}
    mapping = {str(key): int(value) for key, value in raw_map.items()}
    return struct.float(), func.float(), mapping


def _identity_mapping(circuit: List[object]) -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    width = len(circuit)
    for index, gate in enumerate(circuit):
        name = str(getattr(gate, "name", "") or "")
        if not name:
            continue
        row = int(name) if name.isdigit() else index
        if row >= width:
            row = index
        mapping[name] = row
    return mapping


def _dummy_pair(circuit: List[object]) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    width = max(len(circuit), 1)
    struct = torch.zeros(width, EMBED_DIM)
    return struct, struct.clone(), _identity_mapping(circuit)


def _import_deepgate():
    root = deepgate_root()
    if not root:
        raise ImportError(
            "Set DEEPGATE_PATH to a python-deepgate checkout, or clone it under "
            "third_party/python-deepgate."
        )
    if root not in sys.path:
        sys.path.insert(0, root)
    import deepgate
    from deepgate.utils.circuit_utils import add_node_index, read_file

    return deepgate, add_node_index, read_file


def _embed_with_deepgate(bench_path: str):
    deepgate, add_node_index, read_file = _import_deepgate()
    tmp = tempfile.mkdtemp(prefix="s-imply-aig-")
    aig_path = os.path.join(tmp, "circuit.bench")
    try:
        _aig_circuit, idx_map = bench_to_aig_file(bench_path, aig_path)
        _lines, _count, index_map = add_node_index(read_file(aig_path))
        mapping: Dict[str, int] = {}
        for original, aig_name in idx_map.items():
            dense = index_map.get(str(aig_name))
            if dense is None:
                continue
            mapping[str(original)] = int(dense)
        if not mapping:
            raise RuntimeError("AIG conversion produced an empty gate map")

        device = embed_device_from_env()
        model = deepgate.Model()
        model.load_pretrained()
        model, device = to_device_with_fallback(model, device)
        model.eval()
        parser = deepgate.BenchParser()
        graph = parser.read_bench(aig_path)
        try:
            graph = graph.to(device)
            with torch.no_grad():
                hs, hf = model(graph)
        except Exception as exc:
            if device.type != "mps":
                raise
            print(f"[embed] MPS DeepGate inference failed ({exc}); falling back to CPU.")
            device = torch.device("cpu")
            model = model.to(device)
            graph = parser.read_bench(aig_path).to(device)
            with torch.no_grad():
                hs, hf = model(graph)
        return hs.detach().cpu().float(), hf.detach().cpu().float(), mapping
    finally:
        try:
            os.remove(aig_path)
        except OSError:
            pass
        try:
            os.rmdir(tmp)
        except OSError:
            pass


class EmbeddingExtractor:
    """Load a circuit cache, run DeepGate, or return zero embeddings."""

    def extract_embeddings(
        self,
        bench_path: str,
        pre_parsed_circuit: Optional[List[object]] = None,
    ):
        if pre_parsed_circuit is None:
            circuit, _total = parse_bench_file(bench_path)
        else:
            circuit = pre_parsed_circuit

        for path in _cache_candidates(bench_path):
            if not os.path.isfile(path):
                continue
            cached = _load_cache(path)
            if cached is not None:
                struct, func, mapping = cached
                return struct, func, mapping, circuit

        try:
            struct, func, mapping = _embed_with_deepgate(bench_path)
        except Exception as exc:
            print(f"[embed] DeepGate unavailable for {bench_path}: {exc}. Using zeros.")
            struct, func, mapping = _dummy_pair(circuit)
            return struct, func, mapping, circuit

        dest = embedding_cache_path(bench_path)
        torch.save(
            {"struct_emb": struct, "func_emb": func, "gate_mapping": mapping},
            dest,
        )
        return struct, func, mapping, circuit

    def cleanup(self) -> None:
        """Release extractor state. DeepGate is loaded per call and not retained."""
        return None


def bench_to_embed(bench_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(struct_emb, func_emb)`` for one ``.bench`` file."""
    extractor = EmbeddingExtractor()
    try:
        struct, func, _mapping, _circuit = extractor.extract_embeddings(bench_path)
        return struct, func
    finally:
        extractor.cleanup()
