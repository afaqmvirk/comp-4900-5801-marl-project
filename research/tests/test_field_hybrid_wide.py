from lunar import field_hybrid_wide as wide


def card(name, total=.9, normal=.96, ordinary_switched=.1, dense_switched=.4):
    return dict(candidate=name, objective=total, objective_1=normal,
                hand_fraction_1=ordinary_switched, hand_fraction_2=dense_switched)


def test_entry_conditions_apply_to_both_samples_and_ties_use_candidate_label():
    entries = list(wide.options())
    screen = {k: card(k) for k in entries}
    final = {k: card(k) for k in entries}
    genuine = [k for k in entries if k not in {*wide.original.CONTROLS, wide.REFERENCE}]
    a, b, c = genuine[:3]
    screen[a] = card(a, ordinary_switched=.36)
    final[b] = card(b, total=1., normal=.949)
    final[c] = card(c, dense_switched=.24)
    winner, ledger = wide._select({"screen": list(screen.values()), "development": list(final.values())})
    assert ledger[a]["screen"] == ["over_35_percent_nominal_activation"]
    assert ledger[b]["development"] == ["nominal_loss_over_half_point"]
    assert ledger[c]["development"] == ["under_25_percent_dense_activation"]
    assert winner == min(set(genuine) - {a, b, c})


def test_no_eligible_settings_deploys_the_frozen_previous_gate():
    rows = [card(k, dense_switched=0.) for k in wide.options()]
    winner, ledger = wide._select({"screen": rows, "development": rows})
    assert winner == wide.REFERENCE
    assert all(issues["screen"] and issues["development"] for issues in ledger.values())
