# 📖 LogInsight Auto‑Responder

**LogInsight Auto‑Responder** is a server‑less AI assistant that continuously ingests real‑time application logs, detects anomalies, and automatically drafts contextual incident‑response messages for DevOps teams. By surfacing actionable insights and suggested remediation steps, it dramatically reduces Mean Time To Acknowledge (MTTA) and helps keep production systems healthy.

---

## 🚀 Features

| ✅ | Feature |
|---|---|
| **Real‑time log ingestion** | Streams logs from CloudWatch to OpenSearch via Lambda |
| **Anomaly detection** | Uses Amazon Bedrock (foundation model) to spot out‑of‑norm patterns |
| **Auto‑drafted incident messages** | Generates concise, context‑rich response drafts (Slack/Email ready) |
| **Configurable severity thresholds** | Tune detection sensitivity per service or environment |
| **Secure secret handling** | API keys & model credentials stored in Secrets Manager |
| **Event‑driven architecture** | EventBridge routes detection events to downstream workflows |
| **Persisted evidence** | Stores raw logs and AI‑generated insights in S3 for audit |
| **Observability** | CloudWatch metrics & dashboards for latency, success/failure rates |
| **Infrastructure as Code** | CloudFormation (or CDK) template to spin up the whole stack |

---

## 📋 Prerequisites

| Requirement | Details |
|---|---|
| **AWS Account** | With permissions to create Lambda, OpenSearch, S3, EventBridge, Secrets Manager, CloudWatch, and Bedrock resources |
| **AWS CLI** | `>= 2.13` |
| **Python** | `3.10` or newer (used for Lambda runtime) |
| **Node.js** (optional) | `>= 18` if you prefer CDK |
| **Docker** | For local Lambda testing (`sam build --use-container`) |
| **AWS SAM CLI** | `>= 1.80` (or CDK if you prefer) |
| **OpenSearch domain** | Version 2.x (or compatible) |
| **Bedrock model access** | e.g., `anthropic.claude-v2` or `meta.llama2-70b` (must be enabled in your account) |
| **IAM permissions** | See `IAM_POLICY.md` for a minimal policy example |

---

## 📦 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/your-org/loginsight-auto-responder.git
cd loginsight-auto-responder
```

### 2️⃣ Install Python dependencies (for local testing)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3️⃣ Deploy the infrastructure

You can deploy with **AWS SAM** (recommended) or **CDK**.

#### Using SAM

```bash
sam build
sam deploy --guided
```

During the guided deployment you’ll be asked for:
- Stack name (e.g., `loginsight-auto-responder`)
- Region
- Parameter values (see *Configuration* below)
- Whether to save a `samconfig.toml` for future runs

#### Using CDK (optional)

```bash
cdk bootstrap
cdk deploy
```

### 4️⃣ Verify deployment

```bash
aws cloudformation describe-stacks --stack-name loginsight-auto-responder
```

You should see resources such as:
- `LogIngestionLambda`
- `AnomalyDetectionLambda`
- `OpenSearchDomain`
- `IncidentDraftS3Bucket`
- `EventBridgeRule`

---

## ⚙️ Configuration

| Environment Variable | Description | Example |
|---|---|---|
| `OPENSEARCH_ENDPOINT` | OpenSearch domain URL (no `https://`) | `search-loginsight-abc123.us-east-1.es.amazonaws.com` |
| `OPENSEARCH_INDEX` | Index where raw logs are stored | `app-logs` |
| `S3_BUCKET` | Bucket for storing raw logs & AI drafts | `loginsight-artifacts` |
| `BEDROCK_MODEL_ID` | Bedrock model identifier | `anthropic.claude-v2` |
| `ANOMALY_THRESHOLD` | Float (0‑1) – sensitivity of detection | `0.75` |
| `SLACK_WEBHOOK_URL` | (Optional) Slack incoming webhook for auto‑post | `https://hooks.slack.com/services/...` |
| `SECRET_ARN` | ARN of Secrets Manager secret containing any API keys | `arn:aws:secretsmanager:us-east-1:123456789012:secret:loginsight/creds-abc123` |
| `LOG_LEVEL` | Python logging level (`INFO`, `DEBUG`, etc.) | `INFO` |

**How to set them**

- **Via SAM parameters** – add them to `samconfig.toml` under `parameter_overrides`.
- **Via CDK** – use `cdk.json` or context values.
- **Manually** – edit the Lambda environment variables in the console (not recommended for production).

---

## ▶️ Usage

### 1️⃣ Log ingestion (automatic)

CloudWatch Logs from your applications should be forwarded to the **LogIngestionLambda** (configured via subscription filter). No manual steps required after deployment.

### 2️⃣ Anomaly detection (automatic)

When new logs land in OpenSearch, an EventBridge rule triggers **AnomalyDetectionLambda**. If an anomaly is detected, the function:

1. Calls Bedrock to generate a draft incident message.
2. Stores the draft in S3 (`<timestamp>/draft.json`).
3. Publishes a notification to the configured Slack webhook (or SNS topic).

### 3️⃣ Retrieve a draft manually (CLI)

```bash
aws s3 cp s3://loginsight-artifacts/2024-11-05T14:23:00Z/draft.json - | jq .
```

Sample output:

```json
{
  "title": "🚨 High Error Rate Detected in service‑payment",
  "summary": "Error rate spiked to 12.4% (baseline 2.1%) over the last 5 minutes.",
  "suggested_actions": [
    "Check recent deployments (commit abcdef)",
    "Inspect downstream API latency",
    "Roll back to previous stable version if needed"
  ],
  "log_excerpt": [
    "2024-11-05T14:22:45Z ERROR payment-service ...",
    "2024-11-05T14:22:46Z ERROR payment-service ..."
  ],
  "severity": "high",
  "timestamp": "2024-11-05T14:23:00Z"
}
```

### 4️⃣ Integrate with your incident platform

- **Slack** – Use the provided webhook URL.
- **PagerDuty / Opsgenie** – Forward the S3 object via an SNS subscription or invoke a custom webhook from the Lambda.

---

## 🛠️ AWS Setup Guide

Below is a high‑level checklist of resources created by the SAM/CFN template. If you prefer to create them manually, follow the order.

| Resource | Purpose | Important Settings |
|---|---|---|
| **S3 Bucket** (`loginsight-artifacts`) | Stores raw logs & AI‑generated drafts | Versioning enabled, server‑side encryption (SSE‑S3) |
| **OpenSearch Domain** | Indexes incoming logs for fast search | Fine‑grained access control, encryption at rest, node count based on volume |
| **Lambda – LogIngestion** | Pulls CloudWatch logs → OpenSearch | Runtime: Python 3.10, 512 MB memory, 30 s timeout |
| **Lambda – AnomalyDetection** | Runs Bedrock model, drafts incident | Runtime: Python 3.10, 1024 MB memory, 5 min timeout |
| **EventBridge Rule** | Triggers detection Lambda on new log index docs | Pattern: `opensearch:DocumentCreated` |
| **Secrets Manager** | Holds Bedrock credentials / optional API keys | Rotation disabled (static model access) |
| **CloudWatch Log Group** (`/aws/lambda/LogIngestionLambda`) | Monitoring & alerts | Metric filters for error rates |
| **IAM Role** (`LogInsightExecutionRole`) | Grants least‑privilege access to all services | Policies: `AmazonOpenSearchFullAccess`, `AWSLambdaBasicExecutionRole`, `SecretsManagerReadWrite`, `BedrockInvokeFullAccess`, `S3FullAccess` (scope to bucket) |
| **Optional – SNS Topic** | Fan‑out to PagerDuty, Email, etc. | Subscribe your endpoints |

**Manual creation steps (if needed)**

```bash
# 1. Create S3 bucket
aws s3api create-bucket --bucket loginsight-artifacts --region us-east-1
aws s3api put-bucket-versioning --bucket loginsight-artifacts --versioning-configuration Status=Enabled

# 2. Create OpenSearch domain (example)
aws opensearch create-domain \
  --domain-name loginsight-domain \
  --engine-version OpenSearch_2.11 \
  --cluster-config InstanceType=m5.large.search,InstanceCount=2 \
  --ebs-options EBSEnabled=true,VolumeSize=20,VolumeType=gp2

# 3. Store Bedrock model ARN in Secrets Manager
aws secretsmanager create-secret \
  --name loginsight/bedrock \
  --secret-string '{"model_id