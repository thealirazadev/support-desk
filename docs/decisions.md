# Decisions

## The core is vendored, and checked for drift

Each agent system lives in its own repository so it can be read, run and deployed alone. They
share `teamcore`. It is copied into `src/teamcore` (tests in `tests/core`) rather than installed
from another repository, so CI and Docker builds never depend on a second repo being reachable or
public. A published package was weighed and set aside for now: it would add a release step and a
second repository to every change, for code that changes together with the teams that use it.

Copies are kept identical by a check, not by hope. `tests/core/core.sha256` records a checksum of
every core file and `tests/core/test_vendored.py` fails CI if a file no longer matches it, so a
core edit made without the sync step fails. The check runs inside one repository: it cannot see
the other copies, so a change recorded here but never copied across is not caught. Change the
core in one repository, run `python scripts/sync_core.py --record`, then `python
scripts/sync_core.py ../<other repo>` for each of the others, and compare the manifests if in
doubt.

## Models propose, code decides

No agent performs a side effect. Agents return pydantic objects; code validates them against
what was really retrieved, fetched or computed, and only code sends, submits, writes or deploys.
Prompts still ask for good behaviour, but no guarantee depends on a prompt being obeyed.

## Approvals bind to a hash and are single use

A boolean "approved" flag invites two bugs: acting on a payload that was edited after approval,
and acting twice when two workers pick up the same job. `ApprovalStore` stores a SHA-256 of the
canonical JSON payload. `consume()` is one conditional `UPDATE ... WHERE status = 'approved' AND
payload_hash = ? AND consumed_at IS NULL`, so it succeeds once, for the exact payload approved.
Side effects consume before they act: a crash can lose an action, which needs a fresh approval,
but can never repeat one.

## Structured output, validated anyway

The client asks for JSON-schema output when the server supports it, but every reply is validated
with pydantic regardless. A reply that fails validation goes back once with the error. One repair
fixes most formatting slips; more would let a confused model burn the budget.

## Retries live in the client, revisions live in the pipeline

Transport problems (429, 5xx, timeouts) are retried with backoff and jitter in the client.
Content problems (an ungrounded answer, a failing test, a critic's objection) are handled by the
pipeline with an explicit cap, because only the pipeline knows what a second attempt should change.

## Grounding is checked, not requested

An answer must cite passages from this ticket's retrieval, not any id the model happens to know.
A reply that promises a refund or credit, or contains someone else's email address, is replaced
by an escalation. These checks are deterministic and cheap, and they never pass a reply a person
would call made up.

## BM25 for the help center

A help center has hundreds of pages, not millions. BM25 needs no embedding service and gives a
score that can be thresholded: when nothing matches well, the ticket goes to a person without the
model being asked to answer from nothing. An embedding retriever can replace `KnowledgeBase`
behind the same `search()` call.

## SQLite for the queue

The escalation queue suits one host. For several workers, swap it for Postgres; the interface is
two methods.

## Postgres for anything shared

SQLite is the default so the repo runs with nothing installed, but every store is written with
SQLAlchemy Core and tested on Postgres too. Escalations, rate-limit windows and vectors live in
one Postgres, so several API replicas share one queue and one limit.

## Hybrid retrieval, still thresholded

Keywords miss paraphrases; vectors miss exact terms like order or product codes. Both rankings
are fused with reciprocal rank fusion, which needs no score calibration between them. A passage
is only returned if it clears the BM25 bar or the similarity bar, so "nothing relevant" still
reaches a person instead of the model.

## Shopify with a read-only token

The integration needs only `read_orders`. Even if every other check failed, the token cannot
refund, cancel or edit anything. Order ids are reduced to alphanumerics before they reach
Shopify's search syntax, so a ticket cannot widen the query.

## OpenTelemetry, not a metrics library

Spans and metrics go out over OTLP, so the same build reports to Prometheus, Grafana, Datadog or
Honeycomb through a collector. Without an endpoint the API is a no-op, so tests and laptops pay
nothing for it.

## Retries only when repeating is harmless

Every outbound call (model, Shopify, HubSpot, job boards, search, GitHub) goes through one retry
policy in `teamcore.http`. Reads and other idempotent calls retry 429s, 5xx, timeouts and dropped
connections with backoff, jitter and `Retry-After`. A `POST` that creates something is retried
only when it provably never took effect (the connection failed, or the server answered 429): after
a timeout or a 5xx it may already exist, and a second copy (a duplicate CRM record, note or pull
request) is worse than a reported error. Calls that are safe to repeat say so with
`idempotent=True`.

## Sign-ins are throttled per client address

Rate limits and failed sign-ins are counted per client address, never per credential: keyed by
the token, every wrong guess would start a fresh bucket. After 10 failed sign-ins in 5 minutes an
address gets 429, even with a correct token, counted in the database so it holds across replicas.
Behind a reverse proxy, start uvicorn with `--forwarded-allow-ips` (or `FORWARDED_ALLOW_IPS`) set
to the proxy's address so the real client address is used.

## Nothing blocks the event loop

SQLAlchemy and the stores are synchronous. Routes that touch them are plain functions, which
FastAPI runs in its thread pool; async code that needs the database (pipelines, the rate-limit
check) calls it through a worker thread. One slow query never stalls every other request.

## Lists are paged, startup is race-free, clients are closed

Every list endpoint takes `limit` (at most 500) and `offset`. Tables are created through
`teamcore.create_tables`, which holds a Postgres advisory lock, so several workers starting at
once can't race to create the same table. HTTP clients, pools and engines are closed when the
service shuts down.

## Tickets are idempotent

Every resolution is stored by ticket id. A ticket posted twice (a client retry, a duplicate
webhook) gets the first resolution back without running the agents again, and two workers
racing on one ticket keep whichever resolution was stored first. The stored resolution remembers
whose ticket it was: the same id with a different customer email is refused (409), because the
first reply can hold that customer's order details. A search or order-system outage
escalates the ticket to a person instead of returning an error.
