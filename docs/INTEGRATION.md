# Connect a catalogue to Store AI Starter

This project supplies reusable search, structured plans and a human-review
workflow, not a prebuilt Shopify/WooCommerce plugin or a production service.
Start with a read-only product feed, then add a separately reviewed write
adapter if needed. The same mapping works with a REST/GraphQL API, CSV/JSON
export, or your own service.

## 1. Map your catalogue to the common model

Fetch the product catalogue in your own connector using a read-only credential
and vendor-supported pagination. Normalize one row per item. Use stable IDs;
never use a name or slug as the sole write identity.

| Source data | Search document | Admin catalogue model |
| --- | --- | --- |
| Stable product ID | `Document.id` (string) | local `CatalogItem.id` (integer), mapped to the external ID |
| Product title | `title` | `name` |
| Handle / slug | optional metadata | `slug` (unique stable lookup) |
| Plain-text description | `text` | `description` |
| SEO title and description | optional metadata | `meta_title`, `meta_description` |
| Item revision | optional metadata | `version` plus authoritative external revision |
| Creation provenance | omit from customer search | `ai_generated=False` for pre-existing/manual products |

Include category, public tags and appropriate public description in the search
text; never index payment, customer, order, authentication, supplier or
unpublished business data. Prices and stock can change; fetch their authoritative
live values from your commerce platform when rendering a search result. They
are not writable by this starter's current plan schema.

## 2. Read-only search integration

Run the Quickstart server locally. Post a document with your proposer key,
inspect its exact pending preview, and have a human approve it with a separate
reviewer key. Then query search through your authenticated backend proxy (not
a public client containing API keys):

```sh
curl -X POST http://127.0.0.1:8000/documents \
  -H 'X-API-Key: dev-proposer-key' -H 'Content-Type: application/json' \
  -d '{"id":"demo-101","title":"Solar panel","text":"Portable solar panel for camping","metadata":{"category":"outdoors"}}'
# 202 returns an action_id. Inspect the returned action using GET /actions/{id}.
# The reviewer, not the proposer or AI, approves it.
curl -X POST http://127.0.0.1:8000/actions/action-1/approve \
  -H 'X-API-Key: dev-reviewer-key'
curl 'http://127.0.0.1:8000/search?q=solar&limit=5' \
  -H 'X-API-Key: dev-proposer-key'
```

Replace action-1 with the actual returned ID. Search returns IDs, titles and
scores; your storefront loads current product details from the commerce API.
The demo index is in-memory and insert-only through the public API; for real
sync, implement upsert/delete/reindex, retries, pagination and persistence.
Default feature hashing is lexical, not a real semantic model; opt into the
local embedding provider as described in the README.

## 3. Admin integration

The injection point is `create_app(..., catalog=your_catalog)`; use the
`CatalogStore` interface (`list`, `get`, `lookup_all`, `lookup`, `add`,
`update_fields`, `delete`) as a starting point. The reference store is a
synthetic in-memory object. A real connector needs durable identity mapping
and revisions; don't simply replace these methods with uncontrolled network
writes.

1. Import an authoritative snapshot, mark all pre-existing items manual
   (`ai_generated=False`), and preserve a stable external ID mapping.
2. Use `POST /agent/plan` with the proposer capability. Inspect
   `GET /actions/{id}` for the frozen pending operations and digest.
3. Display old/new values, item identity and version in a reviewer UI. Require
   explicit human approval. Never give the model or customer the reviewer key,
   and never automatically approve a generated plan.
4. Before applying to the real platform, validate every operation and
   authoritative revision again. Implement an idempotent and transactional
   execution boundary, or durable compensation/reconciliation for remote
   APIs without transactions. Bind the execution receipt to the approved digest
   and stable external IDs. A local demo approval does not authorize an arbitrary
   external API call. Deletion of manual items is rejected; rollback in the
   starter reverts creates only, not updates or deletes.
5. Keep remote write credentials server-side with the smallest necessary
   permissions. Record actor, approved digest, result and errors. Test duplicate
   approvals, concurrent edits, partial failure, rate limits and restart.

Neither the synthetic catalogue nor the example below sends a real write request.
The local approval gateway is not a distributed transaction manager. Production
multi-user auth, durable approvals and external execution are your responsibility.

## 4. Platform-specific connector responsibilities

| Platform | Read/catalogue side | Write side (implement separately) |
| --- | --- | --- |
| WooCommerce | Read product IDs, names, slugs, descriptions and public attributes through its authenticated catalogue API. | Dedicated minimal-permission server credential; resolve stable product ID and revision; verify/record approved field updates. |
| Shopify | Read products through the supported Admin API and preserve stable global product IDs as strings. | Server-side app token, approved scoped mutations, revision/idempotency checks and rate-limit handling. |
| Custom storefront | Fetch public catalogue records from its internal API or a read-only database/export. | Implement an approved command handler with database transactions, version checks and durable audit. |

Use the current official platform documentation for authentication, permissions
and endpoint versions. No vendor API client or credentials are bundled. Do not
put admin tokens in browser code or expose this starter directly to the internet.

## 5. Run the offline example

```sh
pip install -e '.[dev]'
python examples/catalog_bridge.py
```

The example imports two fictional catalogue products, explicitly simulates a
reviewer for document indexing and an AI-generated demo product, searches the
documents, rejects a proposer approval, and rejects a repeated reviewer
approval. It proves the common local interface, not integration with any live
commerce platform.

For opt-in genuine embeddings and an OpenAI-compatible provider, follow the
README. A remote LLM can receive catalogue names/slugs/provenance and commands
before approval; approval gates mutations, not disclosure or charges.
