# support-desk

A customer support team: a triage agent routes each ticket to a grounded answer, a safe order
lookup in Shopify, or a person, and the customer gets one clear reply.

```mermaid
flowchart LR
    T[Ticket] --> TR[Triage agent<br/>topic, urgency, route]
    TR --> P{Policy in code}
    P -- refund, dispute, legal, urgent --> ES
    P -- knowledge --> KB[Hybrid retrieval<br/>BM25 + pgvector] --> KA[Knowledge agent<br/>answer + citations]
    P -- action --> AA[Action agent<br/>picks a read-only tool] --> TOOL[Shopify order lookup<br/>scoped to the customer] --> AR[Reply agent]
    KA --> CHK{Reply checks}
    AR --> CHK
    CHK -- ok --> R[One reply]
    CHK -- ungrounded, promises money,<br/>leaks an address --> ES[Escalation agent<br/>summary for a person]
    ES --> Q[(Escalation queue<br/>Postgres)] --> R
```

## Guardrails

- **Refunds go to people.** Tickets that mention refunds, chargebacks, disputes, cancellations or
  legal action skip the model's route and are escalated with a summary. So are urgent tickets.
- **Grounded answers only.** Retrieval only returns passages that clear a relevance bar, the
  knowledge agent is only called when some do, and its answer must cite passages from that
  retrieval. Otherwise the ticket escalates.
- **Allowlisted, read-only actions.** The action agent can choose `get_order_status` or
  `get_tracking`, nothing else. Code checks the order belongs to the customer who wrote in and
  that it is the order triage extracted. A missing order and someone else's order look the same.
  The Shopify token only needs the `read_orders` scope, and order ids that aren't plain
  alphanumerics never reach Shopify's search syntax.
- **Reply checks.** A reply that promises a refund or credit, or contains an email address other
  than the customer's, is not sent; the ticket escalates instead.
- **Failure escalates.** Model errors, invalid output, budget exhaustion and an unreachable order
  system all end in the queue, never in an error page. If even the summary fails, the person gets
  the raw ticket.
- **Idempotent escalations** per ticket id (safe under concurrent retries), ordered by urgency.

## Integrations

| Piece | Production | Demo and tests |
| --- | --- | --- |
| Orders | Shopify Admin GraphQL API (`SUPPORT_ORDERS=shopify`), throttle-aware retries | `data/orders.json` |
| Retrieval | Hybrid: BM25 plus pgvector (HNSW, cosine) fused with reciprocal rank fusion; embeddings from any OpenAI-compatible `/embeddings` endpoint | BM25 only, or a deterministic offline embedder |
| Storage | Postgres (escalations, rate limits, vectors) | SQLite |
| Telemetry | OTLP to any OpenTelemetry collector | JSON lines in `var/traces.jsonl` |

For hybrid retrieval, set `SUPPORT_RETRIEVAL=hybrid` with a Postgres `DATABASE_URL` and run
`support-desk index` whenever the help center changes; it only re-embeds pages whose text changed.

## HTTP API

| Route | Auth | What it does |
| --- | --- | --- |
| `POST /tickets` | bearer | Resolve a ticket; returns the reply, route, citations and trace id |
| `GET /escalations` | bearer | The open queue, most urgent first |
| `POST /escalations/{id}/resolve` | bearer | Close an escalation (`{"by": "name"}`) |
| `GET /healthz`, `GET /readyz` | none | Liveness, and readiness (database reachable) |

Authenticated routes are rate limited per client address (`SUPPORT_RATE_LIMIT` per minute), and an
address with 10 failed sign-ins in 5 minutes is refused for a while; both are counted in the
database so they hold across replicas. `GET /escalations` pages with `limit` and `offset`. Posting
a ticket id that was already resolved returns the stored resolution without calling the model;
the same id with a different customer email gets 409, never the first customer's reply.
`serve --workers N` runs N processes.

## Run it

```bash
uv run support-desk ask --email maya@example.com "Where is my order A1001?"
uv run support-desk queue
SUPPORT_API_TOKEN=change-me uv run support-desk serve
uv run support-desk eval                                   # offline; --live uses LLM_*
```

With Postgres (pgvector), on loopback with a read-only filesystem, and optionally the
OpenTelemetry collector and Prometheus with the alert rules in `deploy/`:

```bash
cp .env.example .env              # set LLM_*, SUPPORT_API_TOKEN, POSTGRES_PASSWORD
docker compose up --build
docker compose --profile observability up --build
curl -H "Authorization: Bearer $SUPPORT_API_TOKEN" -H 'content-type: application/json' \
  -d '{"id":"t1","customer_email":"maya@example.com","subject":"Order","body":"Where is A1001?"}' \
  http://127.0.0.1:8000/tickets
```

## Load testing

CI pushes 300 tickets through the real app (20 at a time) with a fixed model reply and fails if
any request errors or p95 latency passes 2 seconds. For a real run against a deployment:

```bash
SUPPORT_API_TOKEN=... uv run --with locust locust -f load/locustfile.py --host https://desk.example.com
```

## Evals

`evals/cases.jsonl` covers answerable questions, ungrounded citations, no retrieval match, order
lookups, another customer's order, a missing order number, forced refund escalation, a drafted
refund promise, and a prompt injection that tries to leak another customer's email. Metrics:
route accuracy, groundedness and reply safety.

## What still needs your credentials

Everything above is tested in CI without paid services: Shopify and the embeddings API against
recorded response shapes, Postgres and pgvector for real. Three things can only be checked with
your accounts: a Shopify custom app token (`read_orders`), an embeddings API key, and a live run
of the evals (`support-desk eval --live`) against your model, which measures the prompts.

## Setup

```bash
uv sync
uv run pytest                      # no network or API key needed
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost:5432/test uv run pytest   # + Postgres
uv run support-desk eval
docker build -t support-desk . && docker run --rm support-desk eval
```

## Under the hood: teamcore

`src/teamcore` is the small core shared by all five agent repos. It is vendored (copied in, the
same in every repo) so this repo's tests, CI and image depend on nothing outside it. A test fails
if this copy no longer matches its recorded checksums, which ship with the core;
`scripts/sync_core.py` records them and copies a change across.

- **Models propose, code decides.** An `Agent` takes instructions and returns one validated
  pydantic object; a reply that fails validation goes back once with the error. Agents never act.
  Code checks their output against what was really retrieved, fetched or computed, and only code
  performs side effects.
- **Approvals are a gate in code.** `ApprovalStore.consume(request_id, payload)` succeeds only if
  a named person approved that exact payload (bound to its SHA-256) and nobody has used the
  approval. Editing after approval voids it; consuming is one conditional `UPDATE`, so two workers
  can't both act. Reviewers decide in a web screen or over a JSON API
  (`teamcore.web.approvals_router`). This desk doesn't use it: its only actions are read-only.
- **Storage on SQLite or Postgres.** Every store uses SQLAlchemy Core. `DATABASE_URL` takes a
  SQLite path for one host or a `postgresql://` URL for anything shared; CI runs the store tests on
  both.
- **Schema migrations.** Alembic histories for the core's tables and this team's, applied on first
  use under a lock or as a release step with `support-desk db upgrade` (`DB_AUTO_MIGRATE=false`).
  Tests fail if the migrations and the table definitions disagree.
- **Budgets and caps.** Every run has a cap on model calls (and optionally tokens); revise loops
  have fixed caps on top. The model client caps in-flight calls per process.
- **Retries where they belong.** Model and third-party HTTP calls retry 429s, 5xx and timeouts
  with backoff, jitter and `Retry-After`; other errors fail at once with the status. A request that
  creates something is never repeated once it may have taken effect.
- **Observability.** Every step is a span and every model call records latency, tokens and outcome.
  Set `OTEL_EXPORTER_OTLP_ENDPOINT` and traces and metrics go to any OpenTelemetry collector;
  `deploy/` has a collector config, a Prometheus config and alert rules. Emails, phone numbers and
  card-like numbers are masked before anything leaves the process.
- **Secrets from files.** Any secret setting also reads `<NAME>_FILE` (Docker and Kubernetes
  secrets), which wins over the variable.
- **HTTP services.** Shared building blocks: bearer auth, rate limits and failed sign-in throttling
  per client address stored in the database (so they hold across replicas), paged lists, routes
  that never block the event loop, `/healthz` and `/readyz`, and strict security headers.
- **Any OpenAI-compatible model.** `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY` select OpenAI,
  [llm-gateway](https://github.com/thealirazadev/llm-gateway), vLLM or Ollama.
- **Offline tests and evals.** `ScriptedLLM` replays fixed replies per agent, so every test and
  eval runs in CI with no network or API key.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                        # strict
uv run pytest --cov=support_desk --cov=teamcore
```

CI runs lint and strict typing, the tests on Python 3.12 and 3.13 against SQLite and a real
Postgres with pgvector (95% coverage floor), the load smoke test, the eval set, and a Docker build
that runs the evals inside the image.

## Related

Five agent systems built on the same core:

- [lead-research](https://github.com/thealirazadev/lead-research): public-web prospecting, evidence-checked scoring, approved outreach
- [job-apply](https://github.com/thealirazadev/job-apply): fit scoring, fact-checked CVs and cover letters, approved submission
- [dev-team](https://github.com/thealirazadev/dev-team): plan, build, test, capped fixer, reviewed deploys
- [data-analyst](https://github.com/thealirazadev/data-analyst): read-only SQL, typed stats, a critic, charts

## License

MIT
