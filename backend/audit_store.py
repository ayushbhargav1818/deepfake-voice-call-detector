"""Cloud-compatible forensic scan audit store (DynamoDB schema mirror).

Stores scan records in data/cloud_scan_history.json using the exact schema
designed for the AWS DynamoDB `voice_scan_history` table. If `RESULTS_TABLE`
is configured in the environment with valid AWS credentials, it also writes
directly to Amazon DynamoDB.
"""
import json
import os
import time
from decimal import Decimal

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_PATH = os.path.join(ROOT_DIR, "data", "cloud_scan_history.json")


def _load_raw():
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def load_history(limit=50):
    """Return most recent forensic scan records, newest first."""
    records = _load_raw()
    return list(reversed(records[-limit:]))


def clear_history():
    """Clear stored local audit records."""
    if os.path.exists(HISTORY_PATH):
        os.remove(HISTORY_PATH)


def log_scan(scan_id, filename, result, inference_ms, mode="Local"):
    """Persist one forensic scan record to local audit store (and DynamoDB if configured)."""
    risk_score = float(result["risk_score"])
    if risk_score >= 80.0:
        alert_status = "CRITICAL - SNS Alert Triggered"
    elif risk_score >= 50.0:
        alert_status = "FLAGGED - Suspicious"
    else:
        alert_status = "NORMAL - Clear"

    record = {
        "scan_id": scan_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epoch": int(time.time()),
        "filename": filename,
        "risk_score": risk_score,
        "verdict": result["verdict"],
        "inference_ms": int(inference_ms),
        "alert_status": alert_status,
        "mode": mode,
        "segments_count": len(result.get("segments", [])),
    }

    records = _load_raw()
    records.append(record)
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    table_name = os.environ.get("RESULTS_TABLE")
    if table_name:
        try:
            import boto3
            dynamodb = boto3.resource("dynamodb")
            ddb_item = json.loads(json.dumps(record), parse_float=Decimal)
            dynamodb.Table(table_name).put_item(Item=ddb_item)
        except Exception:
            pass

    return record
