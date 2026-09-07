import json

p = json.load(open("examples/qwen3-8b_profile.json", "r", encoding="utf-8"))

print("=== TOP LEVEL ===")
print(f"Model: {p.get('model_label')}")
print(f"Total failures: {p.get('total_failures')}")
print(f"Total recoverable: {p.get('total_recoverable')}")
print(f"Calibration date: {p.get('calibration_date')}")

scan = p.get("signal_scan", {})
print(f"\n=== SIGNAL SCAN ===")
print(f"n_signals_tested: {scan.get('n_signals_tested')}")
print(f"correction: {scan.get('correction')}")
print(f"best_surviving_signal: {json.dumps(scan.get('best_surviving_signal'), indent=2, ensure_ascii=False)}")

# Show all surviving signals
signals = scan.get("signals", [])
print(f"\n=== SURVIVING SIGNALS ===")
for s in signals:
    if s.get("survives_correction"):
        name = s.get("signal", s.get("name", ""))
        d = s.get("cohens_d", "")
        pa = s.get("p_adjusted", "")
        direction = s.get("direction", "")
        print(f"  {name}: d={d}, p_adj={pa}, direction={direction}")

print(f"\n=== HOLDOUT ===")
print(json.dumps(p.get("holdout_validation", {}), indent=2, ensure_ascii=False)[:500])
print(f"\n=== TASK HOLDOUT ===")
print(json.dumps(p.get("task_holdout_validation", {}), indent=2, ensure_ascii=False)[:800])
