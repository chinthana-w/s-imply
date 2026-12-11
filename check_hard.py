import json

with open("docs/itc99_gate_report_600.json", "r") as f:
    data = json.load(f)
hard_ai = [
    fault
    for fault in data.get("per_fault", [])
    if fault.get("ok") and fault.get("classic_backtracks", 0) > 0
]
print("Count:", len(hard_ai))

