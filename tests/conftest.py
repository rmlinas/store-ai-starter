import pytest

_PROXY_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


@pytest.fixture(autouse=True)
def isolate_proxy_environment(monkeypatch):
    """Tests must be isolated from inherited proxy environment variables."""
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
