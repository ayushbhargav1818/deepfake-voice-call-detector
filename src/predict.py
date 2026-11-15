"""Run a trained model on one audio file."""
import joblib
import numpy as np

from .features import SEG_SECONDS, extract_features, load_audio, split_segments


def load_model(path="models/voice_detector.joblib"):
    return joblib.load(path)


def predict_array(y, model):
    segs = split_segments(y)
    feats = np.array([extract_features(s) for s in segs])
    scores = model.predict_proba(feats)[:, 1]          # P(fake) per segment
    risk = float(np.mean(scores))
    return {
        "risk_score": round(risk * 100, 1),
        "verdict": "Likely AI-generated" if risk >= 0.5 else "Likely real",
        "segments": [
            {"start": i * SEG_SECONDS, "end": (i + 1) * SEG_SECONDS,
             "fake_probability": round(float(s) * 100, 1)}
            for i, s in enumerate(scores)
        ],
    }


def predict_file(path, model=None):
    model = model or load_model()
    return predict_array(load_audio(path), model)


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(predict_file(sys.argv[1]), indent=2))
