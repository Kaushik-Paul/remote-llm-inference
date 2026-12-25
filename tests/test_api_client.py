from __future__ import annotations

import argparse

import pytest
import start_server
from api_client import add_connection_options


@pytest.mark.parametrize(
    ("state", "variable", "url"),
    [
        (None, None, "http://127.0.0.1:8080/v1"),  # the SSH tunnel
        ({"port": 8090}, None, "http://127.0.0.1:8090/v1"),  # on the GPU machine
        ({"port": 8090}, "http://other/v1", "http://other/v1"),
    ],
)
def test_default_address(monkeypatch, state, variable, url):
    monkeypatch.setattr(start_server, "read_state", lambda: state)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    if variable:
        monkeypatch.setenv("LLM_BASE_URL", variable)
    parser = argparse.ArgumentParser()
    add_connection_options(parser)
    assert parser.parse_args([]).base_url == url
