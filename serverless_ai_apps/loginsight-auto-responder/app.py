import os
import json
import logging
import base64
import uuid
import time
import re
import gzip
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import boto3
import certifi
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
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
METRICS_NAMESPACE = os.getenv("METRICS_NAMESPACE", "LoginsightAutoResponder")
# Dead letter queue for failed log events
DLQ_QUEUE_URL = os.getenv("DLQ_QUEUE_URL")            # optional SQS queue URL for failed events
DLQ_MAX_RETRIES = int(os.getenv("DLQ_MAX_RETRIES", "3"))

# LLM input sanitization limits
MAX_LOG_SAMPLE_LENGTH = int(os.getenv("MAX_LOG_SAMPLE_LENGTH", "4000"))
# Batch processing configuration
BATCH_MAX_LINES = int(os.getenv("BATCH_MAX_LINES", "50"))
BATCH_MAX_CHARS = int(os.getenv("BATCH_MAX_CHARS", str(MAX_LOG_SAMPLE_LENGTH)))

# ----------------------------------------------------------------------
# Structured JSON logging with correlation ID support
# ----------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    """JSON log formatter with correlation ID support."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add correlation ID if present
        if hasattr(record, "correlation_id"):
            log_data["correlation_id"] = record.correlation_id
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in {
                "name", "msg", "args", "created", "filename", "funcName",
                "levelname", "levelno", "lineno", "module", "msecs",
                "message", "msg", "name", "pathname", "process", "processName",
                "relativeCreated", "thread", "threadName", "exc_info",
                "exc_text", "stack_info", "correlation_id"
            }:
                log_data[key] = value
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_data, default=str)


def setup_logging() -> logging.Logger:
    """Configure structured JSON logging."""
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Add JSON formatter to stdout handler
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    
    return logger


logger = setup_logging()

# ----------------------------------------------------------------------
# CloudWatch metrics client
# ----------------------------------------------------------------------
cloudwatch = boto3.client("cloudwatch", config=Config(
    retries={"max_attempts": 3, "mode": "standard"},
    region_name=AWS_REGION,
))


def emit_metric(metric_name: str, value: float = 1.0, unit: str = "Count", dimensions: Optional[Dict[str, str]] = None) -> None:
    """Emit a custom CloudWatch metric."""
    try:
        metric_data = {
            "MetricName": metric_name,
            "Value": value,
            "Unit": unit,
            "Timestamp": datetime.now(timezone.utc),
        }
        if dimensions:
            metric_data["Dimensions"] = [{"Name": k, "Value": v} for k, v in dimensions.items()]
        
        cloudwatch.put_metric_data(
            Namespace=METRICS_NAMESPACE,
            MetricData=[metric_data],
        )
    except (BotoCoreError, ClientError) as exc:
        logger.warning("Failed to emit metric %s: %s", metric_name, exc)


# ----------------------------------------------------------------------
# Correlation ID context management
# ----------------------------------------------------------------------
_correlation_id: Optional[str] = None


def set_correlation_id(cid: Optional[str] = None) -> str:
    """Set or generate a correlation ID for the current request."""
    global _correlation_id
    _correlation_id = cid or str(uuid.uuid4())
    return _correlation_id


def get_correlation_id() -> Optional[str]:
    """Get the current correlation ID."""
    return _correlation_id


class CorrelationIdFilter(logging.Filter):
    """Logging filter to inject correlation ID into log records."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        cid = get_correlation_id()
        if cid:
            record.correlation_id = cid
        return True


# Add correlation ID filter to logger
logger.addFilter(CorrelationIdFilter())

# ----------------------------------------------------------------------
# Configuration validation at startup
# ----------------------------------------------------------------------
def validate_config() -> List[str]:
    """Validate required configuration and return list of warnings."""
    warnings = []
    
    if not OPENSEARCH_HOST:
        warnings.append("OPENSEARCH_HOST not set - OpenSearch indexing will fail")
    
    if not SLACK_WEBHOOK_URL and not TEAMS_WEBHOOK_URL:
        warnings.append("Neither SLACK_WEBHOOK_URL nor TEAMS_WEBHOOK_URL set - notifications disabled")
    
    if BEDROCK_MODEL_ID not in {
        "anthropic.claude-v2",
        "anthropic.claude-v2:1",
        "anthropic.claude-instant-v1",
        "anthropic.claude-3-sonnet-20240229-v1:0",
        "anthropic.claude-3-haiku-20240307-v1:0",
    }:
        warnings.append(f"BEDROCK_MODEL_ID '{BEDROCK_MODEL_ID}' may not be available in this region")
    
    if DLQ_QUEUE_URL:
        # Basic URL format validation
        if not DLQ_QUEUE_URL.startswith("https://sqs.") or ".amazonaws.com/" not in DLQ_QUEUE_URL:
            warnings.append(f"DLQ_QUEUE_URL '{DLQ_QUEUE_URL}' does not appear to be a valid SQS queue URL")
    
    return warnings


# Validate config on import
_config_warnings = validate_config()
for warning in _config_warnings:
    logger.warning("Configuration warning: %s", warning)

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
sqs_client = boto3.client("sqs", config=boto_config) if DLQ_QUEUE_URL else None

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
        ca_certs=certifi.where(),
        connection_class=RequestsHttpConnection,
        timeout=30,
        max_retries=3,
    )


opensearch_client = _create_opensearch_client() if OPENSEARCH_HOST else None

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
# Input sanitization for LLM prompts
# ----------------------------------------------------------------------
def _sanitize_log_sample(log_sample: str) -> str:
    """
    Sanitize log sample to prevent prompt injection attacks.
    
    - Limits length to prevent token exhaustion
    - Escapes curly braces to prevent template manipulation
    - Removes potential prompt injection patterns
    - Strips control characters
    """
    if not log_sample:
        return ""
    
    # Limit length
    if len(log_sample) > MAX_LOG_SAMPLE_LENGTH:
        log_sample = log_sample[:MAX_LOG_SAMPLE_LENGTH] + "... [truncated]"
        logger.debug("Log sample truncated", extra={"original_length": len(log_sample), "max_length": MAX_LOG_SAMPLE_LENGTH})
    
    # Escape curly braces to prevent template injection
    log_sample = log_sample.replace("{", "{{").replace("}", "}}")
    
    # Remove potential prompt injection patterns (case-insensitive)
    injection_patterns = [
        r"(?i)ignore\s+previous\s+instructions",
        r"(?i)disregard\s+.*\s+instructions",
        r"(?i)system\s*:\s*",
        r"(?i)assistant\s*:\s*",
        r"(?i)human\s*:\s*",
        r"(?i)user\s*:\s*",
        r"(?i)<\|.*?\|>",
        r"(?i)\[INST\].*?\[/INST\]",
        r"(?i)###\s*(instruction|system|user|assistant)",
        r"(?i)prompt\s*injection",
        r"(?i)you\s+are\s+now\s+",
        r"(?i)act\s+as\s+",
        r"(?i)pretend\s+to\s+be\s+",
    ]
    
    for pattern in injection_patterns:
        log_sample = re.sub(pattern, "[REDACTED]", log_sample)
    
    # Strip control characters except newlines and tabs
    log_sample = "".join(char for char in log_sample if char == "\n" or char == "\t" or ord(char) >= 32)
    
    return log_sample


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def _parse_json_response(text: str) -> Dict[str, Any]:
    """Safely parse JSON from LLM response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse LLM JSON response", extra={"error": str(exc), "response_preview": text[:200]})
        return {}


def _send_webhook(url: str, payload: Dict[str, Any]) -> None:
    """Send a POST request to a webhook (Slack or Teams)."""
    import requests

    start_time = time.time()
    try:
        response = requests.post(url, json=payload, timeout=10)
        response.raise_for_status()
        duration_ms = (time.time() - start_time) * 1000
        logger.info("Webhook sent successfully", extra={"url": url, "duration_ms": duration_ms})
        emit_metric("WebhookSuccess", dimensions={"Target": "Slack" if "slack" in url.lower() else "Teams"})
    except requests.RequestException as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.error("Webhook delivery failed", extra={"url": url, "error": str(exc), "duration_ms": duration_ms})
        emit_metric("WebhookFailure", dimensions={"Target": "Slack" if "slack" in url.lower() else "Teams"})


def _store_incident(incident: Dict[str, Any]) -> None:
    """Index incident document into OpenSearch."""
    if not opensearch_client:
        logger.error("OpenSearch client not initialized - cannot store incident")
        emit_metric("OpenSearchStoreFailure", dimensions={"Reason": "ClientNotInitialized"})
        return

    start_time = time.time()
    try:
        opensearch_client.index(
            index=OPENSEARCH_INDEX,
            body=incident,
            refresh=True,
        )
        duration_ms = (time.time() - start_time) * 1000
        logger.info("Incident stored in OpenSearch", extra={"incident_id": incident.get("id"), "duration_ms": duration_ms})
        emit_metric("OpenSearchStoreSuccess", dimensions={"Index": OPENSEARCH_INDEX})
        emit_metric("OpenSearchStoreLatency", value=duration_ms, unit="Milliseconds", dimensions={"Index": OPENSEARCH_INDEX})
    except os_exceptions.OpenSearchException as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.error("Failed to store incident in OpenSearch", extra={"error": str(exc), "duration_ms": duration_ms})
        emit_metric("OpenSearchStoreFailure", dimensions={"Index": OPENSEARCH_INDEX, "ErrorType": type(exc).__name__})


def _generate_incident_id() -> str:
    """Generate a unique incident identifier."""
    return str(uuid.uuid4())


def _send_to_dlq(event: Dict[str, Any], error: str, retry_count: int = 0) -> bool:
    """
    Send a failed log event to the dead letter queue (SQS) for later reprocessing.
    Returns True if successfully queued, False otherwise.
    """
    if not sqs_client or not DLQ_QUEUE_URL:
        logger.debug("DLQ not configured, skipping dead letter queue")
        return False

    # Check retry limit
    if retry_count >= DLQ_MAX_RETRIES:
        logger.warning("Max DLQ retries exceeded, dropping event", extra={"retry_count": retry_count, "max_retries": DLQ_MAX_RETRIES})
        emit_metric("DLQMaxRetriesExceeded")
        return False

    dlq_message = {
        "original_event": event,
        "error": error,
        "retry_count": retry_count + 1,
        "failed_at": datetime.now(timezone.utc).isoformat(),
        "correlation_id": get_correlation_id(),
    }

    start_time = time.time()
    try:
        sqs_client.send_message(
            QueueUrl=DLQ_QUEUE_URL,
            MessageBody=json.dumps(dlq_message, default=str),
            MessageAttributes={
                "RetryCount": {
                    "StringValue": str(retry_count + 1),
                    "DataType": "Number"
                },
                "ErrorType": {
                    "StringValue": (error.split(':', 1)[0] if ':' in error else 'UnknownError')[:256],
                    "DataType": "String"
                }
            }
        )
        duration_ms = (time.time() - start_time) * 1000
        logger.info("Event sent to DLQ", extra={"retry_count": retry_count + 1, "duration_ms": duration_ms})
        emit_metric("DLQSendSuccess", dimensions={"RetryCount": str(retry_count + 1)})
        emit_metric("DLQSendLatency", value=duration_ms, unit="Milliseconds")
        return True
    except (BotoCoreError, ClientError) as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.error("Failed to send event to DLQ", extra={"error": str(exc), "duration_ms": duration_ms})
        emit_metric("DLQSendFailure", dimensions={"ErrorType": type(exc).__name__})
        return False


def _batch_messages(messages: List[str], max_batch_size: int = BATCH_MAX_LINES, max_chars: int = BATCH_MAX_CHARS) -> List[List[str]]:
    """Batch messages by count and total character length."""
    batches = []
    current_batch = []
    current_chars = 0
    for msg in messages:
        msg_len = len(msg)
        # If adding this message would exceed limits, start a new batch
        if current_batch and (len(current_batch) >= max_batch_size or current_chars + msg_len > max_chars):
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(msg)
        current_chars += msg_len
    if current_batch:
        batches.append(current_batch)
    return batches


# ----------------------------------------------------------------------
# Core processing logic with metrics
# ----------------------------------------------------------------------
def detect_anomaly(log_sample: str) -> Optional[Dict[str, Any]]:
    """Run anomaly detection on a log sample using Bedrock."""
    # Sanitize input to prevent prompt injection
    sanitized_sample = _sanitize_log_sample(log_sample)
    
    start_time = time.time()
    try:
        response = anomaly_chain.run(log_sample=sanitized_sample)
        result = _parse_json_response(response)
        duration_ms = (time.time() - start_time) * 1000
        
        if result.get("anomaly") is True:
            logger.info("Anomaly detected", extra={"reason": result.get("reason"), "duration_ms": duration_ms})
            emit_metric("AnomalyDetected", dimensions={"Model": BEDROCK_MODEL_ID})
            emit_metric("BedrockInferenceLatency", value=duration_ms, unit="Milliseconds", dimensions={"Operation": "AnomalyDetection"})
            return result
        
        logger.debug("No anomaly detected", extra={"duration_ms": duration_ms})
        emit_metric("AnomalyNotDetected", dimensions={"Model": BEDROCK_MODEL_ID})
        emit_metric("BedrockInferenceLatency", value=duration_ms, unit="Milliseconds", dimensions={"Operation": "AnomalyDetection"})
        return None
    except Exception as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.exception("Anomaly detection failed", extra={"error": str(exc), "duration_ms": duration_ms})
        emit_metric("AnomalyDetectionFailure", dimensions={"ErrorType": type(exc).__name__, "Model": BEDROCK_MODEL_ID})
        emit_metric("BedrockInferenceLatency", value=duration_ms, unit="Milliseconds", dimensions={"Operation": "AnomalyDetection"})
        return None


def generate_incident_summary(log_sample: str, reason: str) -> Optional[Dict[str, Any]]:
    """Generate an incident summary using Bedrock."""
    # Sanitize both inputs
    sanitized_sample = _sanitize_log_sample(log_sample)
    sanitized_reason = _sanitize_log_sample(reason)
    
    start_time = time.time()
    try:
        response = summary_chain.run(log_sample=sanitized_sample, anomaly_reason=sanitized_reason)
        summary = _parse_json_response(response)
        duration_ms = (time.time() - start_time) * 1000
        
        if summary:
            logger.info("Incident summary generated", extra={"duration_ms": duration_ms})
            emit_metric("IncidentSummaryGenerated", dimensions={"Model": BEDROCK_MODEL_ID})
            emit_metric("BedrockInferenceLatency", value=duration_ms, unit="Milliseconds", dimensions={"Operation": "SummaryGeneration"})
            return summary
        
        logger.warning("LLM returned empty summary", extra={"duration_ms": duration_ms})
        emit_metric("IncidentSummaryEmpty", dimensions={"Model": BEDROCK_MODEL_ID})
        return None
    except Exception as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.exception("Incident summary generation failed", extra={"error": str(exc), "duration_ms": duration_ms})
        emit_metric("IncidentSummaryFailure", dimensions={"ErrorType": type(exc).__name__, "Model": BEDROCK_MODEL_ID})
        emit_metric("BedrockInferenceLatency", value=duration_ms, unit="Milliseconds", dimensions={"Operation": "SummaryGeneration"})
        return None


def process_log_batch(messages: List[str], source: str) -> None:
    """Process a batch of log messages."""
    if not messages:
        return
    # Concatenate messages with newline
    log_sample = "\n".join(messages)
    logger.debug("Processing log batch", extra={"source": source, "batch_size": len(messages), "sample_length": len(log_sample)})
    emit_metric("LogBatchProcessed", dimensions={"Source": source}, value=len(messages))
    emit_metric("LogMessageProcessed", dimensions={"Source": source}, value=len(messages))
    
    anomaly = detect_anomaly(log_sample)
    if not anomaly:
        return

    summary = generate_incident_summary(log_sample, anomaly.get("reason", ""))
    if not summary:
        return

    incident_id = _generate_incident_id()
    incident_doc = {
        "id": incident_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "log_sample": log_sample,
        "anomaly_reason": anomaly.get("reason"),
        "title": summary.get("title"),
        "description": summary.get("description"),
        "severity": summary.get("severity", "medium"),
        "remediation": summary.get("remediation"),
    }

    _store_incident(incident_doc)
    _notify_incident(incident_doc)
    
    emit_metric("IncidentCreated", dimensions={"Severity": incident_doc.get("severity", "medium"), "Source": source})


def process_log_event(event: Dict[str, Any]) -> None:
    """
    Entry point for a single log event (CloudWatch Logs subscription or S3 object creation).
    Expected event format follows AWS Lambda proxy integration.
    """
    # Set correlation ID for this invocation
    correlation_id = event.get("requestContext", {}).get("requestId") or str(uuid.uuid4())
    set_correlation_id(correlation_id)
    
    logger.info("Processing log event", extra={"event_source": "cloudwatch" if "awslogs" in event else "s3" if "Records" in event else "unknown"})
    emit_metric("LogEventReceived")
    
    start_time = time.time()
    
    try:
        # Determine source
        if "awslogs" in event:
            # CloudWatch Logs subscription
            payload = gzip.decompress(base64.b64decode(event["awslogs"]["data"]))
            logs_data = json.loads(payload)
            log_events = logs_data.get("logEvents", [])
            logger.info("Processing CloudWatch Logs batch", extra={"log_count": len(log_events)})
            emit_metric("CloudWatchLogBatchReceived", value=len(log_events))
            
            # Extract messages and batch them
            messages = [le.get("message", "") for le in log_events if le.get("message", "").strip()]
            batches = _batch_messages(messages)
            for batch in batches:
                process_log_batch(batch, source="cloudwatch")
                
        elif "Records" in event and isinstance(event["Records"], list):
            # S3 event
            s3_records = [r for r in event["Records"] if r.get("eventSource") == "aws:s3"]
            logger.info("Processing S3 event batch", extra={"record_count": len(s3_records)})
            emit_metric("S3EventBatchReceived", value=len(s3_records))
            
            for record in s3_records:
                bucket = record["s3"]["bucket"]["name"]
                key = record["s3"]["object"]["key"]
                _process_s3_object(bucket, key)
        else:
            logger.warning("Unsupported event format received", extra={"event_keys": list(event.keys())})
            emit_metric("UnsupportedEventFormat")
            
    except Exception as exc:
        logger.exception("Failed to process log event", extra={"error": str(exc)})
        emit_metric("LogEventProcessingFailure", dimensions={"ErrorType": type(exc).__name__})
        # Send the entire event to DLQ for reprocessing
        _send_to_dlq(event, str(exc))
    finally:
        duration_ms = (time.time() - start_time) * 1000
        logger.info("Log event processing completed", extra={"duration_ms": duration_ms})
        emit_metric("LogEventProcessingLatency", value=duration_ms, unit="Milliseconds")


def _process_s3_object(bucket: str, key: str) -> None:
    """Download and process a log file from S3 using streaming to avoid OOM."""
    start_time = time.time()
    source = f"s3://{bucket}/{key}"
    line_count = 0
    batch = []
    
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        # Stream the object line by line
        for line_bytes in obj["Body"].iter_lines():
            line = line_bytes.decode("utf-8")
            if line.strip():
                batch.append(line)
                line_count += 1
                if len(batch) >= BATCH_MAX_LINES:
                    process_log_batch(batch, source=source)
                    batch = []
        # Process remaining batch
        if batch:
            process_log_batch(batch, source=source)
        
        logger.info("Processing S3 object completed", extra={"bucket": bucket, "key": key, "line_count": line_count})
        emit_metric("S3ObjectProcessed", dimensions={"Bucket": bucket}, value=line_count)
        
    except (BotoCoreError, ClientError) as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.error("Failed to read S3 object", extra={"bucket": bucket, "key": key, "error": str(exc), "duration_ms": duration_ms})
        emit_metric("S3ObjectReadFailure", dimensions={"Bucket": bucket, "ErrorType": type(exc).__name__})
        # Send S3 event to DLQ for retry
        s3_event = {"Records": [{"s3": {"bucket": {"name": bucket}, "object": {"key": key}}, "eventSource": "aws:s3"}]}
        _send_to_dlq(s3_event, str(exc))
    except Exception as exc:
        duration_ms = (time.time() - start_time) * 1000
        logger.exception("Unexpected error processing S3 object", extra={"bucket": bucket, "key": key, "error": str(exc), "duration_ms": duration_ms})
        emit_metric("S3ObjectProcessingFailure", dimensions={"Bucket": bucket, "ErrorType": type(exc).__name__})
        s3_event = {"Records": [{"s3": {"bucket": {"name": bucket}, "object": {"key": key}}, "eventSource": "aws:s3"}]}
        _send_to_dlq(s3_event, str(exc))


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
    # Set correlation ID from Lambda context if available
    request_id = getattr(context, "aws_request_id", None)
    set_correlation_id(request_id)
    
    logger.info("Lambda invocation started", extra={"request_id": request_id})
    emit_metric("LambdaInvocation")
    
    start_time = time.time()
    try:
        process_log_event(event)
        return {"statusCode": 200, "body": json.dumps({"status": "processed"})}
    except Exception as exc:
        logger.exception("Lambda handler failed", extra={"error": str(exc)})
        emit_metric("LambdaFailure", dimensions={"ErrorType": type(exc).__name__})
        # Send failed event to DLQ
        _send_to_dlq(event, str(exc))
        return {"statusCode": 500, "body": json.dumps({"status": "error", "error": str(exc)})}
    finally:
        duration_ms = (time.time() - start_time) * 1000
        logger.info("Lambda invocation completed", extra={"duration_ms": duration_ms})
        emit_metric("LambdaDuration", value=duration_ms, unit="Milliseconds")