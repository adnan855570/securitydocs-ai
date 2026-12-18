"""Security response headers for the FastAPI API (Step 14, finding F-06).

The API returns JSON, not web pages, so most browser protections are about
making sure a response can never be treated as something else:

- X-Content-Type-Options: nosniff   browsers must not guess a different type
                                    (e.g. run JSON as a script).
- X-Frame-Options: DENY + CSP frame-ancestors 'none'
                                    no other site may embed a response in a frame
                                    (clickjacking of the /docs page).
- Content-Security-Policy: default-src 'none'
                                    a JSON response may load nothing at all. Not
                                    sent on /docs and /redoc, which load the
                                    Swagger/ReDoc UI from a CDN (those pages get
                                    only frame-ancestors).
- Referrer-Policy: no-referrer      never leak the API URL to other sites.
- Cache-Control: no-store on /api/  answers and quotas are per request; shared
                                    caches/proxies must not keep them.
- Strict-Transport-Security         ONLY when enabled (production behind HTTPS).
                                    It tells browsers "always use HTTPS for this
                                    host"; sent from localhost it could break
                                    local http development, so it is off by default.
"""

from starlette.datastructures import MutableHeaders

DOCS_PATHS = ("/docs", "/redoc")
HSTS_VALUE = "max-age=31536000"   # one year; includeSubDomains/preload decided in Step 15


class SecurityHeadersMiddleware:
    """ASGI middleware that adds the headers above to every HTTP response."""

    def __init__(self, app, hsts: bool = False) -> None:
        self.app = app
        self.hsts = hsts

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]

        async def send_with_headers(message):
            # Headers live in the first message of a response ("http.response.start").
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)   # edits message["headers"] in place
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "no-referrer"
                if path.startswith(DOCS_PATHS):
                    headers["Content-Security-Policy"] = "frame-ancestors 'none'"
                else:
                    headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
                if path.startswith("/api/"):
                    headers["Cache-Control"] = "no-store"
                if self.hsts:
                    headers["Strict-Transport-Security"] = HSTS_VALUE
            await send(message)

        await self.app(scope, receive, send_with_headers)
