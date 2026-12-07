"""Langfuse tracing. If no keys are set, every function here quietly does nothing."""

import os
from contextlib import contextmanager

from dotenv import load_dotenv

load_dotenv()  # reads LANGFUSE_* from the .env file, if there is one

_client = None
_ready = False   # True once we have decided whether tracing is on


class NullObservation:
    """Stands in for a Langfuse observation when tracing is off."""

    def update(self, **kwargs):
        return self


def get_client():
    """Return the Langfuse client, or None when no keys are configured."""
    global _client, _ready
    if not _ready:
        _ready = True
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import Langfuse

            _client = Langfuse()  # picks up the three LANGFUSE_* values itself
    return _client


def set_client(client):
    """Choose the client by hand. Tests use this; None turns tracing off."""
    global _client, _ready
    _client = client
    _ready = True


@contextmanager
def observation(name, as_type="span", **kwargs):
    """Open a trace step. Yields an object with .update(...), real or empty."""
    client = get_client()
    if client is None:
        yield NullObservation()
        return
    with client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as step:
        yield step


def current_trace_id():
    client = get_client()
    return client.get_current_trace_id() if client else None


def flush():
    """Send anything still waiting. Call before a short script exits."""
    client = get_client()
    if client:
        client.flush()


if __name__ == "__main__":
    client = get_client()
    if client is None:
        print("Tracing is OFF: LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not found.")
    elif client.auth_check():
        print("Langfuse connection OK. Tracing is ON.")
    else:
        print("Langfuse rejected the keys or host. Check the three values in .env.")