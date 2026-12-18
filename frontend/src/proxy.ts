/**
 * Next.js Proxy (formerly "middleware"): runs before every page request (Step 14).
 *
 * It creates a fresh nonce for each request and sends the Content-Security-Policy
 * that allows only scripts carrying that nonce. Next.js reads the CSP from the
 * REQUEST headers while rendering and adds the nonce to its own <script> tags
 * automatically. This only works for pages rendered per request, which is why
 * src/app/page.tsx awaits connection() (see the Next.js CSP guide).
 *
 * Static security headers (nosniff, Referrer-Policy, ...) are set for every
 * route in next.config.ts; this file adds only the per-request CSP.
 */

import { NextResponse, type NextRequest } from "next/server";

import { buildCsp, createNonce } from "@/lib/csp";

export function proxy(request: NextRequest) {
  const nonce = createNonce();
  const csp = buildCsp({
    nonce,
    apiBaseUrl: process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000",
    isDev: process.env.NODE_ENV === "development",
  });

  // Copy the incoming headers and add ours, so the renderer can see the nonce.
  const requestHeaders = new Headers(request.headers);
  requestHeaders.set("x-nonce", nonce);
  requestHeaders.set("Content-Security-Policy", csp);

  const response = NextResponse.next({ request: { headers: requestHeaders } });
  // The same policy goes to the browser, which enforces it.
  response.headers.set("Content-Security-Policy", csp);
  return response;
}

export const config = {
  matcher: [
    {
      // Pages only: skip static files (they need no CSP) and link prefetches.
      source: "/((?!_next/static|_next/image|favicon.ico).*)",
      missing: [
        { type: "header", key: "next-router-prefetch" },
        { type: "header", key: "purpose", value: "prefetch" },
      ],
    },
  ],
};
