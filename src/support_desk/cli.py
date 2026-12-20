"""``support-desk ask|serve|queue|eval``."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid

from teamcore import LLMSettings

from .models import Ticket
from .settings import Settings, build_desk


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
    serve.add_argument("--insecure-no-auth", action="store_true", help="local testing only")
    sub.add_parser("queue", help="print open escalations")
    ev = sub.add_parser("eval", help="run the eval set")
    ev.add_argument("--live", action="store_true", help="use the configured model, not mocks")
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
    desk = build_desk(settings)
    if args.command == "ask":
        ticket = Ticket(
            id=uuid.uuid4().hex[:12],
            customer_email=args.email,
            subject=args.subject,
            body=args.body,
        )
        print(asyncio.run(desk.handle(ticket)).model_dump_json(indent=2))
        return 0
    if args.command == "queue":
        print(json.dumps(desk.escalations.open(), indent=2))
        return 0

    import uvicorn

    from .api import create_app

    token = os.environ.get("SUPPORT_API_TOKEN")
    if not token and not args.insecure_no_auth:
        parser.error("set SUPPORT_API_TOKEN, or pass --insecure-no-auth for local testing")
    uvicorn.run(create_app(desk, token), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
