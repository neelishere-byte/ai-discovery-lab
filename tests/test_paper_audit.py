from app.main import (discovery_consistency_diagnostics, paper_sample_assessment,
                      research_quality_diagnostics, strategy_unique_signal_audit,
                      unique_signal_group_records)


def record(index, side="LONG", strategy="A", result="TARGET", net_r=4.0):
    return {
        "index": index,
        "side": side,
        "strategy": strategy,
        "result": result,
        "entry": 100.0,
        "stop": 99.0,
        "target": 104.0,
        "exit_price": 104.0 if result == "TARGET" else 99.0,
        "gross_r": net_r,
        "cost_r": 0.0,
        "net_r": net_r,
    }


def test_unique_signal_groups_deduplicate_strategy_repeats():
    rows = [
        record(10, strategy="A"),
        record(10, strategy="B"),
        record(10, side="SHORT", strategy="C"),
        record(11, strategy="A", result="STOP", net_r=-1.0),
    ]

    unique, conflicts = unique_signal_group_records(rows)

    assert len(unique) == 3
    assert conflicts == 0
    assert {(row["index"], row["side"]) for row in unique} == {
        (10, "LONG"), (10, "SHORT"), (11, "LONG")
    }


def test_conflicting_duplicate_group_is_excluded():
    rows = [
        record(10, strategy="A", result="TARGET", net_r=4.0),
        record(10, strategy="B", result="STOP", net_r=-1.0),
        record(11, strategy="A", result="TARGET", net_r=4.0),
    ]

    unique, conflicts = unique_signal_group_records(rows)

    assert len(unique) == 1
    assert unique[0]["index"] == 11
    assert conflicts == 1


def test_sample_assessment_is_not_a_profitability_pass():
    below = paper_sample_assessment({"resolved_trades": 99})
    enough = paper_sample_assessment({"resolved_trades": 100})

    assert below["status"] == "BELOW_SCREEN_SIZE"
    assert enough["status"] == "SCREEN_SIZE_MET"
    assert "does not establish reliability" in enough["note"]



def test_strategy_audit_separates_exclusive_and_shared_groups():
    rows = [
        record(10, strategy="A", result="TARGET", net_r=4.0),
        record(10, strategy="B", result="TARGET", net_r=4.0),
        record(11, strategy="A", result="STOP", net_r=-1.0),
        record(12, side="SHORT", strategy="B", result="STOP", net_r=-1.0),
    ]

    audit = strategy_unique_signal_audit(rows, ["A", "B"])

    assert audit["A"]["unique_signal_count"] == 2
    assert audit["A"]["exclusive_signal_count"] == 1
    assert audit["A"]["shared_signal_count"] == 1
    assert audit["A"]["exclusive_stats"]["resolved_net_r"] == -1.0
    assert audit["A"]["shared_stats"]["resolved_net_r"] == 4.0

    assert audit["B"]["unique_signal_count"] == 2
    assert audit["B"]["exclusive_signal_count"] == 1
    assert audit["B"]["shared_signal_count"] == 1
    assert audit["B"]["exclusive_stats"]["resolved_net_r"] == -1.0
    assert audit["B"]["shared_stats"]["resolved_net_r"] == 4.0



def test_quality_diagnostics_separate_timeouts_and_warn_on_small_sample():
    result = research_quality_diagnostics({
        "events": 10, "resolved_trades": 4, "timeouts": 6,
        "resolved_net_r": -2.0, "resolved_average_r": -0.5,
        "max_drawdown_r": 3.0, "accuracy_95_ci_pct": [5.0, 70.0],
    })
    assert result["status"] == "INSUFFICIENT_SAMPLE"
    assert result["timeout_share_pct"] == 60.0
    assert any("negative" in note.lower() for note in result["findings"])
    assert any("timeout-heavy" in note.lower() for note in result["findings"])
    assert result["win_rate_95_ci_pct"] == [5.0, 70.0]


def test_discovery_consistency_flags_sign_change_between_splits():
    result = discovery_consistency_diagnostics(
        {"resolved_trades": 120, "resolved_net_r": 15.0},
        {"resolved_trades": 110, "resolved_net_r": -8.0},
    )
    assert result["status"] == "DIRECTION_MISMATCH"
    assert "changes sign" in result["explanation"]


def test_discovery_consistency_does_not_call_small_holdout_reliable():
    result = discovery_consistency_diagnostics(
        {"resolved_trades": 120, "resolved_net_r": 15.0},
        {"resolved_trades": 12, "resolved_net_r": 3.0},
    )
    assert result["status"] == "INSUFFICIENT_HOLDOUT_SAMPLE"


def test_temporal_overlap_audit_separates_intersecting_windows():
    from app.main import temporal_overlap_audit

    rows = [
        record(10, strategy="A", result="TARGET", net_r=4.0),
        record(15, strategy="B", result="STOP", net_r=-1.0),
        record(30, strategy="C", result="TARGET", net_r=4.0),
    ]
    for row in rows:
        row["entry_index"] = row["index"] + 1

    audit = temporal_overlap_audit(rows)

    assert audit["unique_signal_groups"] == 3
    assert audit["overlapping_groups"] == 2
    assert audit["non_overlapping_groups"] == 1
    assert audit["overlap_pair_count"] == 1
    assert audit["overlapping_stats"]["resolved_trades"] == 2
    assert audit["non_overlapping_stats"]["resolved_trades"] == 1


def test_temporal_overlap_audit_deduplicates_same_candle_direction():
    from app.main import temporal_overlap_audit

    rows = [
        record(10, strategy="A", result="TARGET", net_r=4.0),
        record(10, strategy="B", result="TARGET", net_r=4.0),
        record(40, strategy="C", result="STOP", net_r=-1.0),
    ]
    for row in rows:
        row["entry_index"] = row["index"] + 1

    audit = temporal_overlap_audit(rows)

    assert audit["unique_signal_groups"] == 2
    assert audit["overlapping_groups"] == 0
    assert audit["non_overlapping_groups"] == 2


def test_temporal_overlap_audit_keeps_timeouts_out_of_resolved_win_rate():
    from app.main import temporal_overlap_audit

    rows = [
        record(10, strategy="A", result="TIMEOUT", net_r=2.0),
        record(12, strategy="B", result="STOP", net_r=-1.0),
    ]
    for row in rows:
        row["entry_index"] = row["index"] + 1

    audit = temporal_overlap_audit(rows)

    assert audit["overlapping_stats"]["timeouts"] == 1
    assert audit["overlapping_stats"]["resolved_trades"] == 1
    assert audit["overlapping_stats"]["win_rate_pct"] == 0.0


def test_paper_research_audit_builds_chronological_folds_and_cost_scenarios():
    from app.main import paper_research_audit

    rows = []
    for index, result, gross in [
        (10, "TARGET", 4.0),
        (20, "STOP", -1.0),
        (30, "TIMEOUT", 1.5),
        (40, "TARGET", 4.0),
        (50, "STOP_FIRST", -1.0),
        (60, "TARGET", 4.0),
    ]:
        row = record(index, result=result, net_r=gross)
        row["gross_r"] = gross
        row["entry_index"] = index + 1
        rows.append(row)

    audit = paper_research_audit(rows)

    assert len(audit["chronological_signal_date_folds"]) == 3
    assert [fold["resolved_trades"] for fold in audit["chronological_signal_date_folds"]] == [2, 1, 2]
    assert [item["assumed_cost_per_event_r"] for item in audit["cost_sensitivity"]] == [0.0, 0.25, 0.5, 1.0]
    assert audit["cost_sensitivity"][0]["resolved_net_r"] == 10.0
    assert audit["cost_sensitivity"][0]["timeout_net_r_estimate"] == 1.5
    assert audit["cost_sensitivity"][1]["resolved_net_r"] == 8.75
    assert "not independent walk-forward validation" in audit["fold_method_note"]
