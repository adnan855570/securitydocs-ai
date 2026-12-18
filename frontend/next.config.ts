import type { NextConfig } from "next";

/**
 * Security headers sent with EVERY route, including static files (Step 14).
 * The per-request Content-Security-Policy (with its nonce) is set in src/proxy.ts.
 */
const securityHeaders = [
  // Never let the browser guess a different content type (e.g. run a file as script).
  { key: "X-Content-Type-Options", value: "nosniff" },
  // Older browsers that ignore CSP frame-ancestors: still refuse to be framed.
  { key: "X-Frame-Options", value: "DENY" },
  // Send only our origin (not full URLs) to other sites, nothing on https -> http.
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  // The page needs none of these powerful browser features: switch them off.
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), payment=(), usb=()" },
  // Our window does not share a browsing context group with pages it opens / that open it.
  { key: "Cross-Origin-Opener-Policy", value: "same-origin" },
  // HSTS ("always use HTTPS for this host") only when explicitly enabled for an
  // HTTPS deployment (Step 15). Sent from local http it would be ignored, but a
  // local https setup could get pinned to HTTPS, so it is opt-in.
  ...(process.env.ENABLE_HSTS === "true"
    ? [{ key: "Strict-Transport-Security", value: "max-age=31536000" }]
    : []),
];

const nextConfig: NextConfig = {
  // Do not advertise the framework in an "X-Powered-By: Next.js" header.
  poweredByHeader: false,
  // Step 15 (Docker): `next build` also writes .next/standalone, a minimal
  // server.js plus only the node_modules files it really uses, so the runtime
  // image needs no `npm install`. `npm run dev` is unaffected, but Next.js does not
  // support `next start` with this setting: `npm start` runs the standalone server
  // instead (after copying the static files next to it, see package.json).
  output: "standalone",
  // Step 14: cacheComponents/partialPrefetching (scaffold defaults) were removed.
  // A nonce-based CSP needs each page to be rendered per request; a prerendered
  // static shell cannot carry a fresh nonce (Next.js CSP guide).
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
  async headers() {
    return [{ source: "/:path*", headers: securityHeaders }];
  },
};

export default nextConfig;
