# Changelog

## 2026-12 — Enterprise RAG v2
- `rag_on_aws/enterprise-knowledge-base-rag` rebuilt: Bedrock KB on S3 Vectors with direct ingestion and document ACLs; federated retrieval from SaaS tools over MCP (per-user tokens via AgentCore Identity/Gateway); RRF fusion + rerank; Claude Opus 5.5 on Bedrock with native search-result citations and refusal fallback; Bedrock Guardrails with contextual grounding; agentic mode; RAG exposed as an MCP server; OIDC auth; tests; new CloudFormation.
- Removed README entry for the nonexistent customer-support RAG app.
- Other apps: stray markdown fences removed and retired Claude 3 model IDs replaced. Their `app.py` files are truncated upstream and still need to be completed.
