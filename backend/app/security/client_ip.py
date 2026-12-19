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
- client_ip_header = "cf-connecting-ip" (Step 15D.1): the visitor's address is in
  this ONE header, and every forwarding header and the peer address are ignored.
  This is a property of the DEPLOYMENT, not of the header: anyone can send a header
  with this name. On Render it is trustworthy for public requests, because they pass
  through Cloudflare, which sets the header and refuses requests that bring their own
  (HTTP 403, error 1000). It is NOT checked on Render's private network: a service in
  the same workspace and region could send any value. Elsewhere, leave it switched off.
  If the header is missing or ambiguous, resolve_client_ip raises instead of guessing:
  on Render the peer is a proxy, so using it could give one visitor several quotas and
  let different visitors share one.
- Run uvicorn with --no-proxy-headers so uvicorn does not rewrite the peer
  address itself: all proxy logic lives here.

IPv6: one user typically controls a whole /64 network, so IPv6 clients are
grouped by their /64 prefix; otherwise rotating addresses would bypass the quota.
"""

import ipaddress

from starlette.requests import Request

# Returned when no usable address exists; all such requests share one bucket
# (stricter, never looser).
UNKNOWN_CLIENT = "unknown"


class ClientIdentityError(Exception):
    """The configured client_ip_header is missing or ambiguous. The message contains no address."""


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


def resolve_client_ip(request: Request, trusted_proxy_hops: int, client_ip_header: str | None = None) -> str:
    """The quota key of the client that sent `request` (see module docstring).

    Raises ClientIdentityError if client_ip_header is configured but unusable.
    """
    if client_ip_header:
        # getlist returns one entry per header line: exactly one line is expected.
        lines = request.headers.getlist(client_ip_header)
        # A list such as "a, b" is not a valid address, so normalize_ip returns None for it.
        client = normalize_ip(lines[0]) if len(lines) == 1 else None
        if client is None:
            raise ClientIdentityError(f"{client_ip_header}: expected one valid address in one line, "
                                      f"got {len(lines)} line(s)")
        return client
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
