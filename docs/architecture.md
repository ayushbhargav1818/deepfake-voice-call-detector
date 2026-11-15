# AWS Setup Guide

Follow in this order. Use the region you already work in and keep everything in one region.

## 1. S3 buckets
- `<name>-model` : upload `models/voice_detector.joblib`
- `<name>-frontend` : static website files (optional if you only demo locally)
- Block public access on the model bucket; enable default encryption.

## 2. DynamoDB table
- Table name: `voice-scans`, partition key: `scan_id` (String), on-demand capacity.

## 3. SNS topic (optional)
- Create topic `high-risk-voice-alerts`, subscribe your email, confirm the subscription.

## 4. Lambda function
Librosa and scikit-learn are too large for a normal zip layer, so package the function as a **container image**:

1. Write a `Dockerfile` from the AWS Lambda Python base image, copy `src/` and `backend/`, `pip install -r requirements.txt` (skip streamlit and pytest), and set the handler to `backend.lambda_handler.handler`.
2. Push the image to Amazon ECR and create the Lambda function from it.
3. Set memory to 2048 MB and timeout to 60 s.
4. Environment variables: `MODEL_BUCKET`, `MODEL_KEY`, `RESULTS_TABLE`, `ALERT_TOPIC_ARN`.
5. IAM role needs: S3 `GetObject` on the model bucket, DynamoDB `PutItem` on the table, SNS `Publish` on the topic, CloudWatch Logs.

## 5. API Gateway
- Create an HTTP API with route `POST /predict` integrated with the Lambda.
- Enable CORS. Note the invoke URL and use it as `API_URL` in the dashboard.
- Request size limits apply (API Gateway about 10 MB, Lambda payload 6 MB), so keep test audio short (under about 4 MB). For larger files, upload to S3 with a presigned URL instead.

## 6. Dashboard hosting (optional)
Streamlit needs a server, so it is simplest to demo it from your laptop pointing at `API_URL`. If you want S3 + CloudFront hosting, build a small static HTML/JS page that calls the same API.

## 7. Monitoring and cost
- Check Lambda logs in CloudWatch.
- Set an AWS budget alert, and delete unused ECR images and test data after the demo.
