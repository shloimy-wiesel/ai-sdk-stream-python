"""Identifiers for generated UI message parts."""

from uuid import uuid4


def _make_id() -> str:
    return uuid4().hex
