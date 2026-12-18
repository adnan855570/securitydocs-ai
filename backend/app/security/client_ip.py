"""The ONE place that decides which client a request comes from (Step 13).

Why this is security-sensitive: the quota is per client IP. If the API trusted
any `X-Forwarded-For` header, a caller could send a different fake IP with
every request and never run out of quota.

Rules:
- trusted_proxy_hops = 0 (default, local development): use ONLY the direct TCP
  peer address. X-Forwarded-For is ignored completely, so it cannot be spoofed.
- trusted_proxy_hops = N > 0 (behind N reverse proxies we control): each proxy
  APPENDS the address it received the connection from to X-Forwarded-For. The
  right-most N entries were therefore written by our proxies, and the N-th
  entry from the right is the real client. Everything further left was sent by
  the client and is never trusted.
  Example, N = 1:  "X-Forwarded-For: 6.6.6.6, 203.0.113.7"  ->  203.0.113.7
  (6.6.6.6 was typed by the client; 203.0.113.7 was added by our proxy).
- Run uvicorn with --no-proxy-headers so uvicorn does not rewrite the peer
  address itself: all proxy logic lives here.
- The correct production value (and whether the host uses X-Forwarded-For or
  another header) must be verified against the host's current documentation
  before deployment (Step 15) and audited in Step 14. Nothing here assumes Render.

IPv6: one user typically controls a whole /64 network, so IPv6 clients are
grouped by their /64 prefix; otherwise rotating addresses would bypass the quota.
"""

import ipaddress

from starlette.requests import Request

# Returned when no usable address exists; all such requests share one bucket
# (stricter, never looser).
UNKNOWN_CLIENT = "unknown"


def normalize_ip(value: str | None) -> str | None:
    """Canonical quota key for an IP string, or None if it is not a valid IP."""
    if not value:
        return None
    try:
        address = ipaddress.ip_address(value.strip())
    except ValueError:
        return None
    # "::ffff:203.0.113.7" is an IPv4 address written in IPv6 form: count it as IPv4.
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if isinstance(address, ipaddress.IPv6Address):
        # strict=False: build the /64 network that contains this address.
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return str(address)


def resolve_client_ip(request: Request, trusted_proxy_hops: int) -> str:
    """The quota key of the client that sent `request` (see module docstring)."""
    # request.client is the TCP peer (None in some test/ASGI setups).
    peer = request.client.host if request.client else None
    if trusted_proxy_hops > 0:
        # Step 14: getlist + join reads EVERY X-Forwarded-For line, in order.
        # headers.get() would return only the FIRST line, which a client can
        # send itself; some proxies add their own line instead of appending to
        # the client's one, so the trusted entries can be on a later line.
        header = ",".join(request.headers.getlist("x-forwarded-for"))
        # Split "a, b, c" into ["a", "b", "c"], dropping empty pieces.
        hops = [part.strip() for part in header.split(",") if part.strip()]
        # Fewer entries than trusted proxies = the header was not built by our
        # proxy chain; fall back to the peer instead of trusting it.
        if len(hops) >= trusted_proxy_hops:
            forwarded = normalize_ip(hops[-trusted_proxy_hops])   # N-th from the right
            if forwarded:
                return forwarded
    return normalize_ip(peer) or (f"peer:{peer}" if peer else UNKNOWN_CLIENT)
