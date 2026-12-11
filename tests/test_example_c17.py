import shutil

import torch

from src.ml.data.embedding import EmbeddingExtractor
from src.util.io import parse_bench_file
from src.util.struct import GateType


def test_included_c17_parses():
    circuit, total_gates = parse_bench_file("examples/c17.bench")
    inputs = [gate for gate in circuit if gate.type == GateType.INPT]
    assert len(inputs) == 5
    assert total_gates == 23
    assert circuit[10].type == GateType.NAND
    assert list(circuit[10].fin) == [1, 3]
    assert circuit[23].type == GateType.NAND
    assert list(circuit[23].fin) == [16, 10]


def test_embeddings_fall_back_without_deepgate(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPGATE_PATH", raising=False)
    monkeypatch.delenv("DEEPGATE_ROOT", raising=False)
    bench = tmp_path / "c17.bench"
    shutil.copy("examples/c17.bench", bench)

    extractor = EmbeddingExtractor()
    struct, func, mapping, circuit = extractor.extract_embeddings(str(bench))
    extractor.cleanup()

    assert struct.shape == func.shape
    assert struct.shape[-1] == 128
    assert struct.shape[0] == len(circuit)
    assert mapping["10"] < struct.shape[0]
    assert torch.count_nonzero(struct) == 0
    assert not (tmp_path / ".deepgate_cache").exists()
