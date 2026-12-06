#!/usr/bin/env bash
# Deploy the Enterprise Knowledge RAG v2 stack and write .env for the app.
#   ./aws/deploy.sh [stack-name] [region]
set -euo pipefail
STACK="${1:-enterprise-rag}"
REGION="${2:-${AWS_REGION:-us-east-1}}"
HERE="$(cd "$(dirname "$0")" && pwd)"

aws cloudformation deploy --region "$REGION" --stack-name "$STACK" \
  --template-file "$HERE/cloudformation/template.yaml" \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset

out() { aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }

ENV_FILE="$HERE/../.env"
cat > "$ENV_FILE" <<ENV
ENVIRONMENT=dev
AWS_REGION=$REGION
AUTH_MODE=oidc
OIDC_ISSUER=$(out OidcIssuer)
OIDC_CLIENT_ID=$(out OidcClientId)
KB_ID=$(out KbId)
KB_TYPE=vector
KB_DATA_SOURCE_ID=$(out KbDataSourceId)
DOCUMENTS_BUCKET=$(out DocumentsBucket)
GUARDRAIL_ID=$(out GuardrailId)
GUARDRAIL_VERSION=$(out GuardrailVersion)
CONVERSATION_TABLE=$(out ConversationTable)
MCP_SOURCES_FILE=mcp_sources.yaml
ENV
echo "Wrote $ENV_FILE. Next: cp mcp_sources.example.yaml mcp_sources.yaml, then python knowledge_base_rag.py api"
