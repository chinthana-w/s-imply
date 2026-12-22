from pathlib import Path

from src.atpg.logic_sim_three import reset_gates
from src.atpg.podem import SUCCESS, get_all_faults, initialize, podem, simple_backtrace
from src.util.io import parse_bench_file

CONSUMER_BEFORE_PRODUCER = """
INPUT(1)
INPUT(2)
OUTPUT(4)
4 = NOT(3)
3 = AND(1, 2)
"""


def test_parser_keeps_fanout_when_consumer_precedes_producer(tmp_path: Path):
    bench = tmp_path / "order.bench"
    bench.write_text(CONSUMER_BEFORE_PRODUCER)
    circuit, total_gates = parse_bench_file(str(bench))

    assert total_gates == 4
    assert list(circuit[3].fin) == [1, 2]
    assert 4 in list(circuit[3].fot)
    assert circuit[3].nfo == 1
    assert list(circuit[4].fin) == [3]


def test_repaired_fanout_lets_classic_podem_detect_b01_style_order(tmp_path: Path):
    bench = tmp_path / "order.bench"
    bench.write_text(CONSUMER_BEFORE_PRODUCER)
    circuit, total_gates = parse_bench_file(str(bench))
    initialize(circuit, total_gates)

    detected = 0
    faults = get_all_faults(circuit, total_gates)
    for fault in faults:
        reset_gates(circuit, total_gates)
        result = podem(
            circuit,
            fault,
            total_gates,
            backtrace_func=simple_backtrace,
            timeout=1.0,
            max_backtracks=100,
        )
        detected += int(int(result) == SUCCESS)

    assert detected == len(faults)
