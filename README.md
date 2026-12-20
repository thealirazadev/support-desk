# support-desk

A customer support team: a triage agent routes each ticket to a grounded answer, a safe order
lookup, or a person, and the customer gets one clear reply.

```mermaid
flowchart LR
    T[Ticket] --> TR[Triage agent<br/>topic, urgency, route]
    TR --> P{Policy in code}
    P -- refund, dispute, legal, urgent --> ES
    P -- knowledge --> KB[BM25 over help center] --> KA[Knowledge agent<br/>answer + citations]
    P -- action --> AA[Action agent<br/>picks a read-only tool] --> TOOL[Order lookup<br/>scoped to the customer] --> AR[Reply agent]
    KA --> CHK{Reply checks}
    AR --> CHK
    CHK -- ok --> R[One reply]
    CHK -- ungrounded, promises money,<br/>leaks an address --> ES[Escalation agent<br/>summary for a person]
    ES --> Q[(Escalation queue)] --> R
```

## Guardrails

- **Refunds go to people.** Tickets that mention refunds, chargebacks, disputes, cancellations or
  legal action skip the model's route and are escalated with a summary. So are urgent tickets.
- **Grounded answers only.** Retrieval must clear a score threshold before the knowledge agent is
  called, and its answer must cite passages from that retrieval. Otherwise the ticket escalates.
- **Allowlisted, read-only actions.** The action agent can choose `get_order_status` or
  `get_tracking`, nothing else. Code checks the order belongs to the customer who wrote in and
  that it is the order triage extracted. A missing order and someone else's order look the same.
- **Reply checks.** A reply that promises a refund or credit, or contains an email address other
  than the customer's, is not sent; the ticket escalates instead.
- **Failure escalates.** Model errors, invalid output and budget exhaustion all end in the queue,
  never in an error page. If even the summary fails, the person gets the raw ticket.
- **Idempotent escalations** per ticket id, ordered by urgency.

## Run it

```bash
uv run support-desk ask --email maya@example.com "Where is my order A1001?"
uv run support-desk queue
SUPPORT_API_TOKEN=change-me uv run support-desk serve      # POST /tickets, GET /escalations
uv run support-desk eval                                   # offline; --live uses LLM_*
```

Or as a container, on loopback with a read-only filesystem:

```bash
cp .env.example .env              # set LLM_* and SUPPORT_API_TOKEN
docker compose up --build
curl -H "Authorization: Bearer $SUPPORT_API_TOKEN" -H 'content-type: application/json' \
  -d '{"id":"t1","customer_email":"maya@example.com","subject":"Order","body":"Where is A1001?"}' \
  http://127.0.0.1:8000/tickets
```

Point `SUPPORT_KB_DIR` at a folder of markdown pages and replace `JSONOrderSystem` with your
order API (it only needs `get_order(order_id)`). The API requires a bearer token on every route
but `/healthz`.

## Evals

`evals/cases.jsonl` covers answerable questions, ungrounded citations, no retrieval match, order
lookups, another customer's order, a missing order number, forced refund escalation, a drafted
refund promise, and a prompt injection that tries to leak another customer's email. Metrics:
route accuracy, groundedness and reply safety.

## Setup

```bash
uv sync
uv run pytest                      # 74 tests, no network or API key needed
uv run support-desk eval                  # offline eval set
cp .env.example .env               # then set LLM_* to use a real model
docker build -t support-desk . && docker run --rm support-desk eval
```

## Under the hood: teamcore

`src/teamcore` is the small core shared by all five agent repos. It is vendored (copied in) so
this repo's tests, CI and image depend on nothing outside it.

- **Models propose, code decides.** An `Agent` takes instructions and returns one validated
  pydantic object; a reply that fails validation goes back once with the error. Agents never act.
  Code checks their output against what was really retrieved, fetched or computed, and only code
  performs side effects.
- **Approvals are a gate in code.** `ApprovalStore.consume(request_id, payload)` succeeds only if
  a named person approved that exact payload (it is bound to a SHA-256 of it) and nobody has used
  the approval. Editing after approval voids it; consuming is one conditional `UPDATE`, so two
  workers can't both act.
- **Budgets.** Every run has a cap on model calls (and optionally tokens); revise loops have
  fixed caps on top.
- **Tracing.** Each run is a tree of spans with OpenTelemetry's fields (agent calls with token
  counts, tool calls, checks, side effects), written as JSON lines after emails, phone numbers
  and card-like numbers are masked.
- **Any OpenAI-compatible model.** `LLM_MODEL`, `LLM_BASE_URL` and `LLM_API_KEY` select OpenAI,
  [llm-gateway](https://github.com/thealirazadev/llm-gateway), vLLM or Ollama. Rate limits and
  server errors are retried with backoff and `Retry-After`.
- **Offline tests and evals.** `ScriptedLLM` replays fixed replies per agent, so every test and
  eval runs in CI with no network or API key.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy                        # strict
uv run pytest --cov=support_desk --cov=teamcore
```

CI runs lint and strict typing, the tests on Python 3.12 and 3.13 with a 95% coverage floor, the
eval set, and a Docker build that runs the evals inside the image.

## Related

Five agent systems built on the same core:

- [lead-research](https://github.com/thealirazadev/lead-research): public-web prospecting, evidence-checked scoring, approved outreach
- [job-apply](https://github.com/thealirazadev/job-apply): fit scoring, fact-checked CVs and cover letters, approved submission
- [dev-team](https://github.com/thealirazadev/dev-team): plan, build, test, capped fixer, reviewed deploys
- [data-analyst](https://github.com/thealirazadev/data-analyst): read-only SQL, typed stats, a critic, charts

## License

MIT
