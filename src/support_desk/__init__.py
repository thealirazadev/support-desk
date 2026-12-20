"""Customer support team: triage, grounded answers, safe read-only actions, human escalation."""

from .models import Resolution, Route, Ticket
from .pipeline import DeskConfig, SupportDesk

__all__ = ["DeskConfig", "Resolution", "Route", "SupportDesk", "Ticket"]
