import backend.audit_store as audit_store


def test_log_and_load_history(tmp_path, monkeypatch):
    fake_history = tmp_path / "cloud_scan_history.json"
    monkeypatch.setattr(audit_store, "HISTORY_PATH", str(fake_history))
    monkeypatch.delenv("RESULTS_TABLE", raising=False)

    sample_result = {
        "risk_score": 88.5,
        "verdict": "Likely AI-generated",
        "segments": [{"start": 0, "end": 4, "fake_probability": 88.5}],
    }
    rec = audit_store.log_scan("ABCD1234", "fake_test.mp3", sample_result, 45, mode="REST API")

    assert rec["scan_id"] == "ABCD1234"
    assert rec["alert_status"] == "CRITICAL - SNS Alert Triggered"
    loaded = audit_store.load_history()
    assert len(loaded) == 1
    assert loaded[0]["filename"] == "fake_test.mp3"

    audit_store.clear_history()
    assert audit_store.load_history() == []
