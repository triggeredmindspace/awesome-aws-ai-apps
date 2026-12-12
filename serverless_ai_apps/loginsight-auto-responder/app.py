import os
import json
import logging
import base64
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from opensearchpy import OpenSearch, RequestsHttpConnection, exceptions as os_exceptions
from langchain.llms.bedrock import Bedrock
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

# ----------------------------------------------------------------------
# Configuration (environment variables)
# ----------------------------------------------------------------------
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST")          # e.g. search-domain.region.es.amazonaws.com
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "incidents")
SLACK_WEBHOOK_URL = os.getenv("SLACK_WEBHOOK_URL")    # optional, for Slack alerts
TEAMS_WEBHOOK_URL = os.getenv("TEAMS_WEBHOOK_URL")    # optional, for Teams alerts
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-v2")
ANOMALY_THRESHOLD = float(os.getenv("ANOMALY_THRESHOLD", "0.8"))

# ----------------------------------------------------------------------
# Logging configuration
# ----------------------------------------------------------------------
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# ----------------------------------------------------------------------
# AWS clients with retry configuration
# ----------------------------------------------------------------------
boto_config = Config(
    retries={
        "max_attempts": 5,
        "mode": "standard"
    },
    region_name=AWS_REGION,
    read_timeout=30,
    connect_timeout=10,
)

cloudwatch_logs = boto3.client("logs", config=boto_config)
s3_client = boto3.client("s3", config=boto_config)
secrets_manager = boto3.client("secretsmanager", config=boto_config)

# ----------------------------------------------------------------------
# OpenSearch client (uses signed requests)
# ----------------------------------------------------------------------
def _create_opensearch_client() -> OpenSearch:
    """Create an OpenSearch client with AWS SigV4 signing."""
    from requests_aws4auth import AWS4Auth

    credentials = boto3.Session().get_credentials()
    awsauth = AWS4Auth(
        credentials.access_key,
        credentials.secret_key,
        AWS_REGION,
        "es",
        session_token=credentials.token,
    )
    return OpenSearch(
        hosts=[{"host": OPENSEARCH_HOST, "port": 443}],
        http_auth=awsauth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30,
        max_retries=3,
    )

opensearch_client = _create_opensearch_client()

# ----------------------------------------------------------------------
# Bedrock LLM wrapper
# ----------------------------------------------------------------------
def _create_bedrock_llm() -> Bedrock:
    """Instantiate a Bedrock LLM via LangChain."""
    return Bedrock(
        model_id=BEDROCK_MODEL_ID,
        client=boto3.client("bedrock-runtime", config=boto_config),
        streaming=False,
    )

bedrock_llm = _create_bedrock_llm()

# ----------------------------------------------------------------------
# Prompt templates
# ----------------------------------------------------------------------
ANOMALY_DETECTION_PROMPT = PromptTemplate(
    input_variables=["log_sample"],
    template=(
        "You are an AI assistant that analyses a sample of application logs. "
        "Determine if the logs contain an anomaly. Respond with a JSON object: "
        "{{\"anomaly\": true/false, \"reason\": \"short explanation\"}}.\n\n"
        "Log sample:\n{log_sample}"
    ),
)

INCIDENT_SUMMARY_PROMPT = PromptTemplate(
    input_variables=["log_sample", "anomaly_reason"],
    template=(
        "Based on the following log sample and the identified anomaly reason, "
        "draft a concise incident summary for DevOps, including possible remediation steps. "
        "Return a JSON object with fields: title, description, severity (low/medium/high), "
        "remediation.\n\nLog sample:\n{log_sample}\n\nAnomaly reason: {anomaly_reason}"
    ),
)

anomaly_chain = LLMChain(llm=bedrock_llm, prompt=ANOMALY_DETECTION_PROMPT)
summary_chain = LLMChain(llm=bedrock_llm, prompt=INCIDENT_SUMMARY_PROMPT)

# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _parse_json_response(text: str) -> Dict[str, Any]:
    """Safely parse JSON from LLM response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse LLM JSON response: %s", exc)
        return {}

def _send_webhook(url: str, payload: Dict[str, Any]) -> None:
    """Send a POST request to a webhook (Slack or Teams)."""
    import requests

    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        logger.info("Webhook sent successfully to %s", url)
    except requests.RequestException as exc:
        logger.error("Webhook delivery failed: %s", exc)

def _store_incident(incident: Dict[str, Any]) -> None:
    """Index incident document into OpenSearch."""
    try:
        opensearch_client.index(
            index=OPENSEARCH_INDEX,
            body=incident,
            refresh=True,
        )
        logger.info("Incident stored in OpenSearch with ID %s", incident.get("id"))
    except os_exceptions.OpenSearchException as exc:
        logger.error("Failed to store incident in OpenSearch: %s", exc)

def _generate_incident_id() -> str:
    """Generate a unique incident identifier."""
    import uuid

    return str(uuid.uuid4())

# ----------------------------------------------------------------------
# Core processing logic
# ----------------------------------------------------------------------
def detect_anomaly(log_sample: str) -> Optional[Dict[str, Any]]:
    """Run anomaly detection on a log sample using Bedrock."""
    try:
        response = anomaly_chain.run(log_sample=log_sample)
        result = _parse_json_response(response)
        if result.get("anomaly") is True:
            logger.info("Anomaly detected: %s", result.get("reason"))
            return result
        logger.debug("No anomaly detected.")
        return None
    except Exception as exc:
        logger.exception("Anomaly detection failed: %s", exc)
        return None


def generate_incident_summary(log_sample: str, reason: str) -> Optional[Dict[str, Any]]:
    """Generate an incident summary using Bedrock."""
    try:
        response = summary_chain.run(log_sample=log_sample, anomaly_reason=reason)
        summary = _parse_json_response(response)
        if summary:
            logger.info("Incident summary generated.")
            return summary
        logger.warning("LLM returned empty summary.")
        return None
    except Exception as exc:
        logger.exception("Incident summary generation failed: %s", exc)
        return None


def process_log_event(event: Dict[str, Any]) -> None:
    """
    Entry point for a single log event (CloudWatch Logs subscription or S3 object creation).
    Expected event format follows AWS Lambda proxy integration.
    """
    # Determine source
    if "awslogs" in event:
        # CloudWatch Logs subscription
        payload = base64.b64decode(event["awslogs"]["data"])
        logs_data = json.loads(payload)
        log_events = logs_data.get("logEvents", [])
        for le in log_events:
            message = le.get("message", "")
            _handle_log_message(message, source="cloudwatch")
    elif "Records" in event and isinstance(event["Records"], list):
        # S3 event
        for record in event["Records"]:
            if record.get("eventSource") != "aws:s3":
                continue
            bucket = record["s3"]["bucket"]["name"]
            key = record["s3"]["object"]["key"]
            _process_s3_object(bucket, key)
    else:
        logger.warning("Unsupported event format received.")


def _handle_log_message(message: str, source: str) -> None:
    """Process a single log line."""
    logger.debug("Processing log from %s: %s", source, message[:200])
    anomaly = detect_anomaly(message)
    if not anomaly:
        return

    summary = generate_incident_summary(message, anomaly.get("reason", ""))
    if not summary:
        return

    incident_id = _generate_incident_id()
    incident_doc = {
        "id": incident_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "log_sample": message,
        "anomaly_reason": anomaly.get("reason"),
        "title": summary.get("title"),
        "description": summary.get("description"),
        "severity": summary.get("severity", "medium"),
        "remediation": summary.get("remediation"),
    }

    _store_incident(incident_doc)
    _notify_incident(incident_doc)


def _process_s3_object(bucket: str, key: str) -> None:
    """Download and process a log file from S3."""
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        body = obj["Body"].read().decode("utf-8")
        for line in body.splitlines():
            if line.strip():
                _handle_log_message(line, source=f"s3://{bucket}/{key}")
    except (BotoCoreError, ClientError) as exc:
        logger.error("Failed to read s3://%s/%s: %s", bucket, key, exc)


def _notify_incident(incident: Dict[str, Any]) -> None:
    """Post the incident to the configured Slack and/or Teams webhooks."""
    text = (
        f"*[{str(incident.get('severity', 'medium')).upper()}] {incident.get('title')}*\n"
        f"{incident.get('description')}\n"
        f"*Remediation:* {incident.get('remediation')}\n"
        f"Source: {incident.get('source')} | Incident ID: {incident.get('id')}"
    )
    if SLACK_WEBHOOK_URL:
        _send_webhook(SLACK_WEBHOOK_URL, {"text": text})
    if TEAMS_WEBHOOK_URL:
        _send_webhook(TEAMS_WEBHOOK_URL, {"text": text})


def handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """Lambda entry point for CloudWatch Logs subscriptions and S3 object events."""
    process_log_event(event)
    return {"statusCode": 200, "body": json.dumps({"status": "processed"})}
