"""AWS Lambda handler behind API Gateway.

POST /predict  with JSON body: {"audio_base64": "<base64 of wav/mp3>", "filename": "x.wav"}
Returns the risk score and per-segment scores, and stores the result in DynamoDB.

Environment variables:
    MODEL_BUCKET / MODEL_KEY  - where voice_detector.joblib lives in S3
                                (or bake the model into the container image)
    RESULTS_TABLE             - DynamoDB table name (partition key: scan_id)
    ALERT_TOPIC_ARN           - optional SNS topic for high-risk alerts
"""
import base64
import json
import os
import tempfile
import time
import uuid
from decimal import Decimal

import boto3
import joblib

from src.features import load_audio
from src.predict import predict_array

s3 = boto3.client("s3")
dynamodb = boto3.resource("dynamodb")
sns = boto3.client("sns")

_model = None


def _get_model():
    global _model
    if _model is None:
        local = "/tmp/voice_detector.joblib"
        if not os.path.exists(local):
            s3.download_file(os.environ["MODEL_BUCKET"], os.environ["MODEL_KEY"], local)
        _model = joblib.load(local)
    return _model


def _response(code, body):
    return {"statusCode": code,
            "headers": {"Content-Type": "application/json",
                        "Access-Control-Allow-Origin": "*"},
            "body": json.dumps(body)}


def handler(event, context):
    try:
        body = json.loads(event.get("body") or "{}")
        audio = base64.b64decode(body["audio_base64"])
        suffix = os.path.splitext(body.get("filename", "audio.wav"))[1] or ".wav"
    except Exception:
        return _response(400, {"error": "Send JSON with 'audio_base64'."})

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio)
        path = f.name
    try:
        result = predict_array(load_audio(path), _get_model())
    except Exception as e:
        return _response(422, {"error": f"Could not process audio: {e}"})
    finally:
        os.remove(path)

    result["scan_id"] = str(uuid.uuid4())

    table = os.environ.get("RESULTS_TABLE")
    if table:
        item = json.loads(json.dumps(result), parse_float=Decimal)
        item["timestamp"] = int(time.time())
        dynamodb.Table(table).put_item(Item=item)

    topic = os.environ.get("ALERT_TOPIC_ARN")
    if topic and result["risk_score"] >= 80:
        sns.publish(TopicArn=topic, Subject="High-risk voice detected",
                    Message=f"Scan {result['scan_id']} risk score: {result['risk_score']}%")

    return _response(200, result)
