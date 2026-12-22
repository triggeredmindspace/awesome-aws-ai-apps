# Changelog

- 2026-12-19: Add retry logic with exponential backoff for Bedrock API calls and structured logging
- 2026-12-22: Add content deduplication cache using SHA-256 hashing to avoid redundant Bedrock API calls for identical content, reducing costs and improving response times
