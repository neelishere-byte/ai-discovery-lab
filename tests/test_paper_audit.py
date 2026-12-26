from app.main import paper_sample_assessment, strategy_unique_signal_audit, unique_signal_group_records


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
