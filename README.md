# Deepfake Voice Call Detector

Cloud-based detection of AI-generated (cloned) voices using machine learning.

AI voice-cloning tools can copy a person's voice from a few seconds of audio, and scammers use this for fake emergency and bank calls ("Dad, I've had an accident, send money"). This project takes an audio recording, checks it segment by segment, and returns a **risk score** showing whether the voice is likely real or AI-generated, along with a timeline of suspicious parts.

> The output is a risk score, not legal proof. Accuracy can drop on voice-cloning tools that were not in the training data and on heavily compressed phone audio.

## How it works

```
Upload audio -> split into 4 s segments -> extract features -> ML classifier
            -> per-segment fake probability -> average = final risk score -> dashboard
```

1. **Preprocessing** - 16 kHz mono, amplitude normalization, 4-second segments (Librosa)
2. **Features** - MFCC, LFCC and spectral features (centroid, bandwidth, roll-off, zero-crossing rate), summarized per segment
3. **Models** - SVM, Random Forest and Gradient Boosting (scikit-learn); the best one by Equal Error Rate is saved
4. **Evaluation** - accuracy, precision, recall, F1, confusion matrix, EER; train/test split is done per recording so segments of one file never leak across sets

## AWS architecture

```
User -> S3 + CloudFront (dashboard) -> API Gateway -> Lambda (inference)
                                                        |-> S3 (model)
                                                        |-> DynamoDB (scan history)
                                                        |-> SNS (high-risk alerts)
                                      CloudWatch (logs), IAM (permissions)
```

See [docs/architecture.md](docs/architecture.md) for the setup steps.

## Project structure

```
deepfake-voice-call-detector/
├── src/
│   ├── features.py        # load audio, segment, extract features
│   ├── train.py           # train + compare models, save the best
│   └── predict.py         # score one audio file
├── backend/
│   └── lambda_handler.py  # AWS Lambda entry point (API Gateway)
├── frontend/
│   └── app.py             # Streamlit dashboard (local or cloud mode)
├── data/
│   ├── raw/real/          # real voice audio (not committed)
│   ├── raw/fake/          # AI-generated audio (not committed)
│   └── processed/
├── models/                # trained model (not committed)
├── notebooks/             # experiments
├── tests/
├── docs/synopsis.pdf
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/<your-username>/deepfake-voice-call-detector.git
cd deepfake-voice-call-detector
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Add data
Put real recordings in `data/raw/real/` and fake ones in `data/raw/fake/` (wav, flac or mp3).

Sources:
- A subset of the **ASVspoof 2019** dataset (bona fide = real, spoof = fake)
- Your own samples: record real voices, then generate clones with a TTS / voice-cloning tool

### 2. Train
```bash
python -m src.train
```
Prints metrics for every model and saves the best to `models/voice_detector.joblib`.

### 3. Predict on one file
```bash
python -m src.predict path/to/audio.wav
```

### 4. Run the dashboard
```bash
streamlit run frontend/app.py
```
To use the deployed AWS API instead of the local model, set `API_URL` first:
```bash
export API_URL=https://<api-id>.execute-api.<region>.amazonaws.com/predict
```

### 5. Tests
```bash
pytest
```

## Roadmap

- [ ] Collect and organize dataset
- [ ] Train and compare models, record metrics
- [ ] Deploy inference on AWS Lambda + API Gateway
- [ ] Scan history in DynamoDB and SNS alerts
- [ ] Dashboard hosted on S3 + CloudFront
- [ ] Final report and presentation

Future scope: real-time call analysis, mobile app, Hindi / regional language support, combining audio analysis with transcript-based scam keyword detection (Amazon Transcribe).

## Tech stack

Python, Librosa, scikit-learn, Streamlit, AWS (S3, CloudFront, API Gateway, Lambda, DynamoDB, SNS, CloudWatch, IAM)

## License

For academic use (B.Tech CSE project).
