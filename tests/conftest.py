import pytest

from rag import tracing


@pytest.fixture(autouse=True)
def tracing_off_by_default():
    """Tests must never send traces to a real Langfuse project, even if .env exists."""
    tracing.set_client(None)
    yield
    tracing.set_client(None)