import json
p = json.load(open('examples/qwen3-8b_profile.json', encoding='utf-8'))
rr = p.get('rule_recommendation') or {}
b = rr.get('bail') or {}
print('bail rule:', b.get('rule'))
print('cv:', b.get('cross_validated'))
print('n_folds:', b.get('of_folds'), 'chosen_in:', b.get('signal_chosen_in_folds'))
print()
print('intervention coverage:')
cm = p.get('coverage_matrix', {})
for k,v in cm.items():
    print('  %s: recovered=%s unique=%s' % (k, v.get('recovered'), v.get('unique_recovered')))
print()
print('total failures:', p.get('total_failures'), 'recoverable:', p.get('total_recoverable'))
print('n_probe_runs:', p.get('n_probe_runs'), 'n_intervention_runs:', p.get('n_intervention_runs'))
