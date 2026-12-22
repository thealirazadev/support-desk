"""``support-desk ask|serve|queue|index|eval|db``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid

from teamcore import LLMSettings, configure, make_engine, schema, secret

from .knowledge import load_passages
from .models import Ticket
from .schema import HISTORIES
from .settings import Settings, build_desk, build_embedder
from .vectors import VectorStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="support-desk")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="resolve one ticket and print the result")
    ask.add_argument("--email", required=True)
    ask.add_argument("--subject", default="")
    ask.add_argument("body")
    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=1)
    serve.add_argument("--insecure-no-auth", action="store_true", help="local testing only")
    sub.add_parser("queue", help="print open escalations")
    sub.add_parser("index", help="embed the help center into pgvector (hybrid retrieval)")
    ev = sub.add_parser("eval", help="run the eval set")
    ev.add_argument("--live", action="store_true", help="use the configured model, not mocks")
    schema.add_cli(sub)
    args = parser.parse_args(argv)

    if args.command == "eval":
        from .evaluation import THRESHOLDS, evaluate

        llm = LLMSettings.from_env().build() if args.live else None
        report = asyncio.run(evaluate(llm=llm))
        print(report.render())
        failures = report.failures(THRESHOLDS)
        for failure in failures:
            print(f"FAIL {failure}", file=sys.stderr)
        return 1 if failures else 0

    settings = Settings.from_env()
    if args.command == "db":
        engine = make_engine(settings.database_url)
        try:
            return schema.run_cli(args, engine, HISTORIES)
        finally:
            engine.dispose()
    configure("support-desk")
    if args.command == "index":
        store = VectorStore(
            make_engine(settings.database_url), build_embedder(settings, LLMSettings.from_env())
        )
        print(json.dumps(asyncio.run(store.sync(load_passages(settings.kb_dir)))))
        return 0
    if args.command == "serve":
        import uvicorn

        if not secret("SUPPORT_API_TOKEN") and not args.insecure_no_auth:
            parser.error("set SUPPORT_API_TOKEN, or pass --insecure-no-auth for local testing")
        if args.insecure_no_auth:
            os.environ["SUPPORT_INSECURE_NO_AUTH"] = "1"
        uvicorn.run(
            "support_desk.api:app_from_env",
            factory=True,
            host=args.host,
            port=args.port,
            workers=args.workers,
            proxy_headers=True,
        )
        return 0
    desk = build_desk(settings)
    if args.command == "ask":
        ticket_id = uuid.uuid4().hex[:12]
        ticket = Ticket(
            id=ticket_id, customer_email=args.email, subject=args.subject, body=args.body
        )
        print(asyncio.run(desk.handle(ticket)).model_dump_json(indent=2))
    else:
        print(json.dumps(desk.escalations.open(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
