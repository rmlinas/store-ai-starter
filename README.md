# store-ai-starter

Build an AI-assisted shop or catalogue without handing an AI unrestricted write
access. This FastAPI/Python starter provides two reusable building blocks:

- **Search:** index catalogue documents and retrieve relevant items; opt into
  a local sentence-transformers model for semantic embeddings.
- **Approval-gated admin assistant:** a proposed catalogue change is previewed,
  reviewed by a separate human capability, and executed once only after approval.

For developers exploring AI-assisted e-commerce, internal catalogue tools,
or approval workflows. It is not a storefront, checkout, or production-ready
commerce platform.

> **Version 0.3.0 — educational starter.** All bundled data is fictional.
> Offline defaults require no API keys or model downloads; optional real
> providers are independently configurable. In-memory, single-process,
> loopback-only by default. Not a production security product.

**License: [MIT](LICENSE).**

**Want to connect an existing shop?** Read the [universal catalogue integration guide](docs/INTEGRATION.md) for field mapping, read-only search, approval-gated write integration and platform-specific adapter responsibilities. Run [the offline example](examples/catalog_bridge.py) to see the full local review flow.

## Screenshot

![Store AI Starter catalog bridge demo with search, reviewer preview and an approved synthetic change](docs/screenshots/store-ai-starter.png)

Captured from `python examples/catalog_bridge.py`.

## Honest capabilities (read this first)

- The default `HashingEmbeddingProvider` is **lexical similarity** (SHA-256
  feature hashing over tokens), **not semantic language understanding**.
- The default `DummyLlmProvider` returns **deterministic canned plans** with
  keyword matching — it is **not a real AI engine** and makes no network calls.
- Genuine integrations are included behind the same interfaces:
  `SentenceTransformerEmbeddingProvider` (real semantic embeddings via a local
  sentence-transformers model, optional `models` extra) and
  `OpenAICompatibleLlmProvider` (any OpenAI-compatible chat-completions API).
  Both are **opt-in via environment variables**; the defaults above remain
  offline and require no keys, downloads or network.
- Provider tests use mocked HTTP transports and a fake `sentence_transformers`
  module, so the suite runs with **no network and no model downloads**.
- Everything is **in-memory, non-persistent and single-process**. There is no
  database, no queue and no multi-worker coordination.

## Security model and threat model

- **Two distinct capabilities:** a *proposer* key (agent/requester) and a
  *reviewer* key (human approver). They must be different values.
- Proposer can create documents and agent plans, and read data. It **cannot**
  approve, reject or roll back (403). Reviewer can approve, reject and roll
  back, and retrieve exact pending previews. If no reviewer key is configured,
  all approval endpoints return **503** — self-approval is impossible.
- Every mutation requires a **consume-once `ExecutionTicket`** issued only by
  reviewer approval. Raw plans can never be executed directly, and tickets
  cannot be reused.
- Pending actions carry a **frozen deep-copied payload with a SHA-256 digest**;
  callers cannot mutate them afterwards. The reviewer can retrieve the exact
  pending preview (`GET /actions/{id}`).
- **Approval immutability is enforced at the library boundary:** the canonical
  JSON payload is stored separately, every inspection path (`get`, `preview`,
  `list`) returns detached snapshots/copies, and `consume()` re-verifies the
  digest of the actual canonical payload before returning it. Mutating a
  snapshot — or even the internal mutable record — cannot alter approved
  content that gets executed.
- Agent plans are resolved to **stable item IDs with expected slug, version and
  provenance** at request time. Stale, ambiguous, replaced or conflicting
  targets abort execution without mutation.
- `ai_generated` is **immutable creation provenance**: AI updates never change
  it, so originally manual items keep their deletion protection forever.
- Provider output is validated (dimensions, finite numbers) before a single
  atomic document/vector commit; failures produce typed errors and a `failed`
  action status with no partial state. Pending actions **expire** after a TTL
  (default 1 hour).
- API keys are compared in constant time; interactive docs and the OpenAPI
  schema are disabled so they cannot bypass authentication; the server binds
  to loopback only.
- **No production security claims.** For long-lived or multi-user services,
  add persistent action storage, expiry monitoring, rate limiting and a
  reviewed secrets strategy. Compromise of either capability has the limited
  capabilities described above; keep the reviewer key separate and protected.

## Quickstart

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
export SEMANTIC_SEARCH_API_KEY="dev-proposer-key"
export SEMANTIC_SEARCH_REVIEWER_API_KEY="dev-reviewer-key"
python -m store_ai_starter          # serves on http://127.0.0.1:8000
```

```sh
# propose a document write (proposer key)
curl -X POST -H "X-API-Key: dev-proposer-key" -H "Content-Type: application/json" \
  -d '{"id":"doc-1","title":"Solar guide","text":"solar panel installation"}' \
  http://127.0.0.1:8000/documents
# → 202 {"action_id":"action-1","status":"pending", ...}

# reviewer approves (reviewer key); the proposer gets 403 here
curl -X POST -H "X-API-Key: dev-reviewer-key" \
  http://127.0.0.1:8000/actions/action-1/approve

# semantic search (either key)
curl -H "X-API-Key: dev-proposer-key" \
  "http://127.0.0.1:8000/search?q=solar+panels"

# admin agent: dry-run plan (proposer), then approve to execute (reviewer)
curl -X POST -H "X-API-Key: dev-proposer-key" -H "Content-Type: application/json" \
  -d '{"command":"create a demo item"}' http://127.0.0.1:8000/agent/plan
```

## Real providers (optional)

The approval gateway, validation and storage are provider-agnostic — plug in
genuine models without changing any security behavior.

```sh
# semantic embeddings (local model, downloaded and cached on first use)
pip install -e '.[models,dev]'
export SEMANTIC_SEARCH_EMBEDDINGS=sentence-transformers
# optional; default is sentence-transformers/all-MiniLM-L6-v2
export SEMANTIC_SEARCH_EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"

# real LLM: any OpenAI-compatible chat-completions endpoint
export SEMANTIC_SEARCH_LLM_BASE_URL="http://localhost:11434/v1"   # e.g. Ollama
export SEMANTIC_SEARCH_LLM_MODEL="qwen2.5:7b"
# hosted API alternative:
# export SEMANTIC_SEARCH_LLM_BASE_URL="https://api.openai.com/v1"
# export SEMANTIC_SEARCH_LLM_MODEL="gpt-4o-mini"
# export SEMANTIC_SEARCH_LLM_API_KEY="..."  # environment only, never commit
# for servers without response_format JSON mode:
# export SEMANTIC_SEARCH_LLM_JSON_MODE=false

python -m store_ai_starter
```

Without these variables the server starts with the offline lexical-hashing
embeddings and deterministic dummy LLM (with warnings). API keys and model
secrets are read from the environment only; the server still binds to
loopback and every write still requires reviewer approval.

**External data warning:** when a remote LLM is configured, catalog item
names/slugs/provenance and your commands are sent to that endpoint **before
approval**. Approval gates *writes*, not outbound data transfer or provider
charges. Prefer a local endpoint for sensitive catalogs.

**Transport and configuration rules:**
- Remote endpoints require **HTTPS**; plain HTTP is allowed only for
  loopback hosts (`localhost`, loopback IPs). URLs with userinfo, query or
  fragment are rejected, and errors/startup messages never disclose the raw
  URL or credentials.
- Timeouts must be finite positive numbers; LLM responses are capped at 1 MB.
- Inputs are bounded: agent commands ≤ 4000 chars, document text ≤ 100 000
  chars, and the catalog context sent to the LLM is capped at 200 items.
- Environment proxy variables are **not inherited by default**
  (`trust_env=False`); opt in explicitly with `trust_env=True` or
  `SEMANTIC_SEARCH_LLM_TRUST_ENV=true`. Tests clear proxy env vars.
- Pin a model revision for reproducibility with
  `SEMANTIC_SEARCH_EMBEDDING_REVISION=<revision>`.

**Testing boundaries (read before relying on real providers):** provider
contracts are verified with mocked HTTP transports and a fake
`sentence_transformers` module. Real-model behavior is **unverified**: no live model download or live endpoint smoke test was performed. The `models` extra pulls in
sentence-transformers and its transitive ML stack (e.g. torch); that stack,
and downloaded model artifacts, are **outside** the tested dev lockfile and
the `pip-audit` claim below. To smoke-test your own opt-in setup, use the
Quickstart curl sequence above against your running server.

**Resource boundary:** the provider caps the length of decoded model content, not the complete HTTP response body before buffering. Use trusted configured providers and add streaming transport/body limits, rate limiting, and persistence before deploying beyond local experimentation.

## API overview

| Endpoint | Capability | Approval required |
|---|---|---|
| `GET /health` | public | no |
| `POST /documents` | proposer | yes (reviewer approve creates the document) |
| `GET /documents`, `GET /search` | either | no |
| `GET /actions`, `GET /actions/{id}` | either | no (frozen preview + digest) |
| `POST /agent/plan` | proposer | no (dry run; returns a pending action) |
| `GET /agent/audit` | either | no |
| `POST /actions/{id}/approve` | reviewer | performs the approved write once |
| `POST /actions/{id}/reject` | reviewer | discards the action |
| `POST /agent/rollback/{batch_id}` | reviewer | consume-once rollback ticket |

## Development

```sh
pip install -r requirements-dev.lock.txt
pip install --no-deps -e .
pytest -q
pip-audit -r requirements-dev.lock.txt
```

`requirements-dev.lock.txt` records the **exact tested dependency set**; the
ranges in `pyproject.toml` are not locks. Tested on Python 3.12 with
fastapi 0.170.8, starlette 1.6.0, pydantic 2.14.4, uvicorn 0.58.0, httpx 0.29.0
and pytest 9.2.0 (139 tests passed). `pip-audit` reports **no known vulnerabilities** for the
locked set — this claim covers **only** that locked dev set, not the optional
`models` extra, its transitive ML dependencies or downloaded model artifacts.
Two third-party TestClient/AnyIO deprecation warnings remain.
Tests are isolated from inherited proxy environment variables.

The test suite covers embedding determinism, atomic store behavior under
provider failures and concurrent access, the full approval lifecycle with
proposer/reviewer separation, consume-once tickets, frozen payload digests,
stale/ambiguous/conflicting target rejection, immutable provenance, strict
plan validation and API error scenarios (401/403/404/409/422/502/503).
Real-provider adapters are covered with mocked HTTP transports and a fake
`sentence_transformers` module, including typed error paths, URL/timeout/proxy
configuration rules, decoded response-content limits and an end-to-end approval-gated
agent flow. Regression tests prove approval immutability at the library
boundary and finite, bounded search scores even for huge finite vectors.
All fixtures are synthetic.

A GitHub Actions workflow (`.github/workflows/store-ai-starter.yml`) runs a
clean lockfile install, the full test suite on Python 3.11/3.12/3.13 and
`pip-audit`. Runtime dependencies require Python 3.11+ (fastapi/uvicorn/anyio).

## Dependency and license inventory

| Package | License |
|---|---|
| fastapi | MIT |
| starlette | BSD-3-Clause |
| pydantic / pydantic-core | MIT |
| uvicorn | BSD-3-Clause |
| anyio | MIT |
| httpx | BSD-3-Clause |
| pytest (tests) | MIT |
| sentence-transformers (optional `models` extra) | Apache-2.0 |

## License

[MIT](LICENSE).
