"""Request guards that run BEFORE FastAPI reads or parses a request body (Step 14).

Why a raw ASGI middleware: by the time an endpoint (or a FastAPI dependency)
runs, FastAPI has already read the WHOLE body into memory to parse the JSON.
These checks must happen earlier, while the body is still arriving.

1. Body size (finding F-02): at most MAX_BODY_BYTES per request.
   - A declared Content-Length above the cap is refused immediately (413),
     before a single body byte is read.
   - A body WITHOUT a trustworthy length (chunked/streamed upload) is counted
     chunk by chunk as it arrives; the moment the running total passes the cap
     we answer 413 and stop reading. Memory use is at most one chunk + the cap.
2. Cross-site requests (finding F-01): a browser lets any website send a
   "simple" POST (no preflight) as long as it has no custom headers and no JSON
   Content-Type. FastAPI would still parse such a body as JSON, so a hostile
   page could make its visitors' browsers run paid queries. For state-changing
   methods we therefore require
   - Content-Type: application/json (otherwise 415), which forces browsers to
     do a CORS preflight that only our allowed origins pass, and
   - an Origin header, if present, that is one of the allowed origins (otherwise 403).
   Requests without an Origin header (curl, server-to-server) are not browser
   cross-site requests; they still face the per-IP and global quotas.
"""

import json
import logging
from collections.abc import Iterable

logger = logging.getLogger(__name__)

# 16 KiB: a 1,000-character question is at most ~4 KB of UTF-8 inside a small
# JSON object, so real requests use a fraction of this.
MAX_BODY_BYTES = 16 * 1024
# Methods that can change state or trigger paid work (GET/HEAD/OPTIONS are read-only here).
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


async def _send_json(send, status: int, detail: str) -> None:
    """Send a complete small JSON error response through the raw ASGI `send`."""
    body = json.dumps({"detail": detail}).encode()
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
    })
    await send({"type": "http.response.body", "body": body})


class RequestGuardMiddleware:
    """ASGI middleware enforcing the body-size cap and the cross-site POST rules."""

    def __init__(self, app, allowed_origins: Iterable[str], max_body_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.allowed_origins = frozenset(allowed_origins)
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":          # e.g. "lifespan": nothing to guard
            await self.app(scope, receive, send)
            return

        refusal = self._check_headers(scope)
        if refusal:
            await _send_json(send, *refusal)
            return

        # Shared state for the two closures below (a dict so they can update it).
        state = {"received": 0, "rejected": False, "started": False}

        async def limited_receive():
            """Pass body chunks to the app, counting bytes; stop at the cap."""
            if state["rejected"]:
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                state["received"] += len(message.get("body", b""))
                if state["received"] > self.max_body_bytes:
                    state["rejected"] = True
                    await _send_json(send, 413, "Request body too large")
                    # Tell the app the client is gone so it stops reading the body.
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message):
            # After our 413, drop whatever the app still tries to send
            # (a response can only be sent once).
            if not state["rejected"]:
                if message["type"] == "http.response.start":
                    state["started"] = True
                await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            # The app may raise because the body was cut off; the client already
            # has its 413, so that case needs nothing more.
            if state["rejected"]:
                return
            # Anything else is unexpected: log the details server-side and send a
            # short JSON 500 from HERE, inside the CORS and security-header
            # middleware, so even this response carries those headers (the
            # framework's last-resort 500 would not). Nothing is leaked.
            logger.exception("Unhandled error while serving %s", scope.get("path"))
            if not state["started"]:
                await _send_json(send, 500, "Internal server error")
            else:
                raise   # a response is half-sent: let the server close the connection

    def _check_headers(self, scope) -> tuple[int, str] | None:
        """(status, message) if the request must be refused before reading the body."""
        # ASGI headers are (name, value) byte pairs with lower-case names.
        headers = scope.get("headers", [])
        for name, value in headers:
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    return 400, "Invalid Content-Length header"
                if declared > self.max_body_bytes:
                    return 413, "Request body too large"

        if scope["method"] not in UNSAFE_METHODS:
            return None
        # Every Origin line must be allowed ("null" or an unknown site is refused).
        # Same-origin requests (e.g. "Try it out" on the API's own /docs page)
        # are allowed too: a browser only sends Origin == our own host for pages
        # served by this API, so this can never be a cross-site request.
        origins = [value.decode("latin-1") for name, value in headers if name == b"origin"]
        own_origin = self._own_origin(scope, headers)
        if any(origin not in self.allowed_origins and origin != own_origin for origin in origins):
            return 403, "Cross-origin request not allowed"
        content_types = [value.decode("latin-1") for name, value in headers if name == b"content-type"]
        # "application/json; charset=utf-8" -> "application/json" (parameters ignored).
        media_types = {ct.split(";")[0].strip().lower() for ct in content_types}
        if media_types != {"application/json"}:
            return 415, "Content-Type must be application/json"
        return None

    @staticmethod
    def _own_origin(scope, headers) -> str | None:
        """This API's own origin as the browser sees it, e.g. "http://127.0.0.1:8000"."""
        hosts = [value.decode("latin-1") for name, value in headers if name == b"host"]
        if len(hosts) != 1:
            return None   # missing or ambiguous Host: no same-origin exception
        return f"{scope.get('scheme', 'http')}://{hosts[0]}"
