import json
for name in ['examples/qwen3-8b_profile.json','examples/qwen60_profile.json',
             'examples/qwen_profile.json','examples/granite60_profile.json',
             'examples/granite_profile.json','examples/mini-coder-4b_profile.json']:
    try:
        p = json.load(open(name, encoding='utf-8'))
    except Exception:
        continue
    st = p.get('spike_threshold_calibrated') or {}
    thv = p.get('task_holdout_validation') or {}
    hv = p.get('holdout_validation') or {}
    tr = thv.get('transfer_estimate') or {}
    rr = (p.get('rule_recommendation') or {}).get('bail') or {}
    cvb = (rr.get('cross_validated') or {})
    print(f'--- {name} ---')
    print(f'  signal: {st.get("signal")}  usable: {st.get("usable")}  d={st.get("d")}  bal_acc={st.get("balanced_accuracy")}')
    print(f'  holdout: ran={hv.get("ran")}  train={hv.get("train_balanced_accuracy")} -> test={hv.get("test_balanced_accuracy")}  verdict={hv.get("verdict")}')
    print(f'  task_holdout: ran={thv.get("ran")}  train={thv.get("train_balanced_accuracy")} -> test={thv.get("test_balanced_accuracy")}  verdict={thv.get("verdict")}')
    print(f'  transfer: mean={tr.get("mean_balanced_accuracy")}  p5={tr.get("p5")} p95={tr.get("p95")}  frac_above={tr.get("frac_above_chance")}')
    print(f'  cv: recall={cvb.get("recall")}  fp_rate={cvb.get("fp_rate")}  bal_acc={cvb.get("balanced_accuracy")}')
    print()
