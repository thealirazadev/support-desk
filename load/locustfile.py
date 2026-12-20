"""Load test for a running support desk.

    uv run --with locust locust -f load/locustfile.py --host http://127.0.0.1:8000

Set SUPPORT_API_TOKEN to the server's token. Each simulated user sends a mix of policy questions
and order lookups. With a real model this measures your provider's latency as much as the service,
so point LLM_BASE_URL at a cheap model (or a stub) for capacity tests.
"""

import os
import random
import uuid

from locust import HttpUser, between, task

QUESTIONS = [
    ("Shipping", "How long does standard shipping take?"),
    ("Returns", "How do I start a return for a shirt that doesn't fit?"),
    ("Account", "How do I reset my password?"),
]


class Customer(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        self.client.headers["Authorization"] = f"Bearer {os.environ['SUPPORT_API_TOKEN']}"

    def _ticket(self, subject: str, body: str, email: str = "sam@example.com") -> None:
        self.client.post(
            "/tickets",
            json={
                "id": uuid.uuid4().hex[:16],
                "customer_email": email,
                "subject": subject,
                "body": body,
            },
            name="/tickets",
        )

    @task(3)
    def question(self) -> None:
        self._ticket(*random.choice(QUESTIONS))

    @task(1)
    def order(self) -> None:
        self._ticket("Order", "Where is my order A1001?", "maya@example.com")
