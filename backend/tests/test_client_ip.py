"""Tests for the single client-IP resolver (Step 13).

A Starlette Request is built directly from an ASGI "scope" dict (what the server
hands the app), so the peer address and headers are fully controlled.
"""

import pytest
from starlette.requests import Request

from app.security.client_ip import UNKNOWN_CLIENT, normalize_ip, resolve_client_ip


def _request(peer: str | None = "192.0.2.10", forwarded: str | None = None) -> Request:
    """A request from TCP peer `peer`, optionally with an X-Forwarded-For header."""
    # ASGI headers are (name, value) byte pairs with lower-case names.
    headers = [(b"x-forwarded-for", forwarded.encode())] if forwarded is not None else []
    scope = {"type": "http", "method": "POST", "path": "/api/query", "headers": headers,
             "client": (peer, 50000) if peer else None}
    return Request(scope)


def test_without_trusted_proxy_the_header_is_ignored() -> None:
    # hops=0 (local default): any X-Forwarded-For is client-controlled and ignored.
    assert resolve_client_ip(_request(forwarded="6.6.6.6"), trusted_proxy_hops=0) == "192.0.2.10"


def test_one_trusted_proxy_uses_the_rightmost_entry() -> None:
    # The client typed "6.6.6.6, 7.7.7.7"; our single proxy appended the real address.
    request = _request(peer="10.0.0.1", forwarded="6.6.6.6, 7.7.7.7, 203.0.113.7")
    assert resolve_client_ip(request, trusted_proxy_hops=1) == "203.0.113.7"


def test_two_trusted_proxies_use_the_second_from_the_right() -> None:
    request = _request(peer="10.0.0.2", forwarded="6.6.6.6, 203.0.113.7, 10.0.0.1")
    assert resolve_client_ip(request, trusted_proxy_hops=2) == "203.0.113.7"


@pytest.mark.parametrize("forwarded", [None, "", "203.0.113.7", "not-an-ip, garbage"])
def test_unusable_forwarding_falls_back_to_the_peer(forwarded) -> None:
    # Missing header, too few entries for 2 hops, or an invalid value -> peer address.
    assert resolve_client_ip(_request(peer="10.0.0.1", forwarded=forwarded), trusted_proxy_hops=2) == "10.0.0.1"


def test_spoofing_left_entries_cannot_change_the_key() -> None:
    first = resolve_client_ip(_request(peer="10.0.0.1", forwarded="1.1.1.1, 203.0.113.7"), 1)
    second = resolve_client_ip(_request(peer="10.0.0.1", forwarded="2.2.2.2, 203.0.113.7"), 1)
    assert first == second == "203.0.113.7"


@pytest.mark.parametrize("raw, expected", [
    ("203.0.113.7", "203.0.113.7"),
    (" 203.0.113.7 ", "203.0.113.7"),
    ("::ffff:203.0.113.7", "203.0.113.7"),                    # IPv4-mapped IPv6 -> IPv4
    ("2001:db8:1:2:aaaa::1", "2001:db8:1:2::/64"),            # IPv6 grouped by /64
    ("2001:db8:1:2:ffff:ffff:ffff:ffff", "2001:db8:1:2::/64"),
    ("not-an-ip", None),
    ("", None),
])
def test_normalize_ip(raw: str, expected) -> None:
    assert normalize_ip(raw) == expected


def test_ipv6_addresses_in_one_slash64_share_a_key() -> None:
    a = resolve_client_ip(_request(peer="2001:db8:1:2::10"), 0)
    b = resolve_client_ip(_request(peer="2001:db8:1:2::99"), 0)
    assert a == b == "2001:db8:1:2::/64"


def test_missing_or_non_ip_peer() -> None:
    assert resolve_client_ip(_request(peer=None), 0) == UNKNOWN_CLIENT
    # Starlette's TestClient default peer is the string "testclient".
    assert resolve_client_ip(_request(peer="testclient"), 0) == "peer:testclient"
