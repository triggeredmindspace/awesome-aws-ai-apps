# Enterprise Knowledge RAG on AWS (v2, MVP)

Permission-aware RAG over an **Amazon Bedrock knowledge base** plus the organization's **SaaS tools through MCP**, with grounded, cited answers from **Claude on Amazon Bedrock**.

## Architecture
- **Indexed retrieval**: Bedrock KB (vector on S3 Vectors, or Managed KB), with hybrid search and document ACLs via metadata filters (`allowed_groups` and `allowed_users`). Results are also post-filtered and fail closed.
- **Federated retrieval**: each SaaS tool is an MCP server (a vendor server or an AgentCore Gateway target), configured in `mcp_sources.yaml`. Calls go out per user (`user_jwt` / AgentCore Identity token exchange), so the SaaS system enforces its own permissions. Shared-credential sources must be group-gated. Tokens are never passed through to third parties.
- **Fusion**: weighted reciprocal rank fusion with source diversity, plus an optional Bedrock Rerank pass.
- **Generation**: Claude Opus 5.5 (`AnthropicBedrockMantle`) with `search_result` blocks for native citations, and a refusal fallback to Opus 4.8. An agentic mode lets Claude choose which sources to search.
- **Safety**: Bedrock Guardrails (input check, plus an output check with contextual grounding), OIDC auth, owner-checked conversations (DynamoDB), admin-only ingestion, and an audit log.
- **RAG as an MCP server**: `python knowledge_base_rag.py mcp` exposes `search_enterprise_knowledge`, `ask_enterprise_knowledge` and `list_knowledge_sources`. It is OAuth-protected, uses stateless Streamable HTTP, and enforces the same ACLs.

Code layout: `rag/` (config, auth, acl, retrievers/, fusion, generation, agentic, guardrails, conversations, ingestion, pipeline, api, mcp_server).

## Run
```bash
pip install -r requirements.txt
cp .env.example .env && cp mcp_sources.example.yaml mcp_sources.yaml   # edit both
python knowledge_base_rag.py api   # POST /query, /query/stream, GET /sources, /documents, /feedback
```

## Status / TODO
MVP application code is in place. Not done yet: new CloudFormation (the old `aws/` stack is still the v1 AOSS stack), tests, `docs/ARCHITECTURE.md`, and repo-wide modernization of the other apps.
