from scripts.inventory_benchmarks import inventory


def test_inventory_reports_c17_present_and_suites():
    report = inventory()
    assert "c17" in report["ISCAS85"]["present"]
    assert set(report) == {"ISCAS85", "ISCAS89", "ITC99"}
    assert "c7552" in report["ISCAS85"]["expected"]
    assert "s38584" in report["ISCAS89"]["expected"]
    assert "b19" in report["ITC99"]["expected"]
