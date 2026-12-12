# Enterprise Knowledge RAG: Architecture

## 1. Goals
1. Answer employee questions from **all** company knowledge: curated documents *and* live SaaS systems (Jira, Confluence, ServiceNow, Salesforce, Slack, GitHub ...).
2. **Never show a user something they couldn't open themselves.**
3. Every claim is **cited** to a passage the user can click.
4. Pluggable: adding a SaaS tool is configuration (one MCP server entry), not code.
5. The knowledge layer is itself reusable by other agents (exposed as an MCP server).

## 2. Planes

```
              ┌──────────────── Identity plane ────────────────┐
              │ Company IdP (Cognito / Entra ID / Okta)        │
              │ AgentCore Identity (per-user SaaS OAuth tokens)│
              └───────────────┬────────────────────────────────┘
 user ──OIDC token──► API (FastAPI) / MCP server (/mcp)
                         │
                         ▼  Orchestration plane (rag/pipeline.py)
   input guardrail → history (owner-checked) → query rewrite
                         │ fan-out, per-source timeout
        ┌────────────────┼──────────────────────────────┐
        ▼                ▼                              ▼
  Bedrock KB        MCP source: Jira              MCP source: ServiceNow ...
  (indexed,         (AgentCore Gateway target     (vendor remote MCP server,
  metadata ACL)     or vendor MCP server)         per-user token)
        └────────────────┼──────────────────────────────┘
                         ▼
     ACL post-filter → RRF fusion (source diversity) → optional Rerank
                         ▼
     Claude on Bedrock (search_result blocks → native citations)
                         ▼
     output guardrail (contextual grounding) → DynamoDB turn → audit log
```

## 3. Indexed vs. federated retrieval

| | Indexed (Bedrock KB) | Federated (MCP, query time) |
|---|---|---|
| Freshness | ingestion lag | live |
| ACL | metadata on each chunk (`allowed_groups`/`allowed_users`), filtered in `Retrieve` and re-checked in-process (fail closed) | enforced **by the SaaS system** via the user's own token |
| Quality | semantic + hybrid search, hierarchical chunks, rerank | whatever the tool's search offers |
| Cost | storage + ingestion | per-query API calls |
| Use for | policies, handbooks, runbooks, PDFs | tickets, CRM records, chat, anything that changes hourly |

Rule of thumb: **index what is curated and stable; federate what is live or has complex per-record permissions.** Bedrock Managed KB connectors (SharePoint, Confluence, Drive) are a middle ground: indexed, with per-user ACL checks via `userContext` (`KB_TYPE=managed`, `ACL_MODE=native|both`).

## 4. Connecting SaaS tools through MCP

Each entry in `mcp_sources.yaml` maps **one search tool** on an MCP server to a retriever. The result (structured content, JSON, text, resource links) is normalized to `Passage` objects, so it's fused and cited exactly like KB chunks.

**Recommended topology: one AgentCore Gateway in front of all SaaS MCP servers/APIs.**
- Inbound: Gateway `CUSTOM_JWT` trusting the company IdP, so the app forwards the user's token (`auth.type: user_jwt`). The Gateway is the intended audience, so this isn't token passthrough to a third party.
- Outbound: Gateway targets use AgentCore Identity OAuth providers per SaaS, giving per-user tokens and the SaaS system's own permissions.
- Central place for tool allow-listing, semantic tool search, logging and quotas.

**Direct to a vendor's MCP server:** `auth.type: agentcore_identity`. The app exchanges the user's token for a vendor token (`ON_BEHALF_OF_TOKEN_EXCHANGE`) or a stored 3-legged consent (`USER_FEDERATION`). On first use the source reports `consent_required` with an `authorization_url` the UI shows as "Connect Jira".

**Shared service credentials** (`bearer_env`, `sigv4`, `none`): the SaaS system can't tell users apart, so config validation **requires** `allowed_groups` or an explicit `public: true`.

Protocol: MCP Python SDK 2.x negotiates the stateless 2026-07-28 revision where supported, falls back to the 2025 handshake otherwise, and remembers the negotiated mode per source.

## 5. Security model
- **Prompt injection:** retrieved text arrives as `search_result` content blocks, never inside instructions. The system prompt says results are data. Agentic mode exposes only normalized read-only `search_<source>` tools, never raw SaaS tools (no write actions reachable from injected text). Guardrails `PROMPT_ATTACK` runs on input.
- **No token passthrough:** the user's IdP token goes only to audiences that trust that IdP (this API, AgentCore Gateway, AgentCore Identity). Vendors get vendor-issued tokens.
- **Tool annotations are hints, not guarantees:** the read-only property comes from our own tool surface, not from what a server claims.
- **Fail closed:** chunks with no ACL metadata are hidden. Production refuses `AUTH_MODE=disabled` and `ACL_MODE=none`.
- **Least privilege:** only `INGEST_GROUPS` upload or delete. Conversations are owner-checked (foreign conversations look like 404). No CORS wildcard.
- **Audit:** every query is logged with a pseudonymized user ID, per-source statuses, citations, model, tokens and latency. Question/answer text is included only when `AUDIT_LOG_CONTENT=true`.

## 6. Generation
- Claude Opus 5.5 via `AnthropicBedrockMantle`, adaptive thinking, `effort` per mode (`medium` standard, `high` agentic), prompt caching, streaming.
- Client-side refusal fallback to Opus 4.8 (`BetaRefusalFallbackMiddleware`).
- **Standard mode:** one retrieval round, lowest latency. **Agentic mode:** a bounded tool loop where Claude chooses sources and queries, runs parallel searches, and is forced to answer on the last step.
- Bedrock Guardrails contextual grounding scores the answer against the passages actually used.

## 7. Choosing the vector store

| Option | When |
|---|---|
| **S3 Vectors** (default here) | cheapest at rest, serverless, millions to billions of vectors, latency in the hundreds of ms |
| **Managed Knowledge Base** | want AWS-managed connectors + native per-user ACLs |
| **OpenSearch Serverless** | need lowest latency, heavy hybrid/lexical tuning, aggregations |
| **Aurora pgvector** | already on Postgres, want SQL joins with business data |

## 8. Evaluation & observability
- Offline: Bedrock knowledge base evaluations (retrieval + generation: correctness, faithfulness, citation precision) on a golden set per department. Run on every prompt/model/chunking change.
- Online: thumbs up/down via `/feedback`, guardrail grounding scores, per-source status/latency, and the `consent_required` rate (onboarding friction).
- Agent-level: AgentCore Observability / Evaluations when deployed on AgentCore Runtime.

## 9. Deployment options
- **Container** (ECS Fargate / App Runner) running `knowledge_base_rag.py api` behind an ALB with OIDC.
- **AgentCore Runtime** for the MCP server (`knowledge_base_rag.py mcp`), giving managed identity and scaling.
- Infra: `aws/cloudformation/template.yaml` (S3 Vectors KB, hierarchical chunking, guardrail, DynamoDB, Cognito, least-privilege app role).

## 10. What changed vs. v1 (and since early 2026)

| v1 | v2 |
|---|---|
| Hand-rolled OpenSearch chunk/embed pipeline | Bedrock KB (S3 Vectors) + direct ingestion API |
| No access control | group/user ACLs on every chunk + SaaS-native permissions |
| Documents only | + any SaaS tool through MCP (and the RAG as an MCP server) |
| Regex "[Source: ...]" citations | native `search_result` citations with quotes |
| Claude via `invoke_model` JSON | Anthropic SDK on Bedrock (Mantle), Opus 5.5, adaptive thinking, effort, caching, refusal fallback |
| No guardrails, no auth, wildcard CORS | Guardrails with grounding, OIDC, scoped CORS, audit |
| Single-shot only | standard + agentic retrieval |
