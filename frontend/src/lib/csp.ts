/**
 * Content-Security-Policy for the SecurityDocs page (Step 14, finding F-04).
 *
 * A CSP is a list of rules the BROWSER enforces: even if an attacker managed to
 * inject markup into the page, scripts that do not carry this request's secret
 * nonce are not executed, and the page may only talk to the hosts listed here.
 *
 * The page renders model output as plain React text (no HTML), so XSS is
 * already prevented in the code; the CSP is the second, independent layer.
 */

export interface CspOptions {
  /** Random, per-request value; Next.js adds it to its own <script> tags. */
  nonce: string;
  /** Base URL of the FastAPI backend (the only API the browser calls). */
  apiBaseUrl: string;
  /** `next dev`: React needs eval() for its debugging tools (never in production). */
  isDev: boolean;
}

/** A fresh, unguessable nonce (base64 of a random UUID), as in the Next.js CSP guide. */
export function createNonce(): string {
  return btoa(crypto.randomUUID());
}

/** The origin ("scheme://host:port") of the API, or null if the URL is malformed. */
function originOf(url: string): string | null {
  try {
    return new URL(url).origin;
  } catch {
    return null;
  }
}

/** Build the CSP header value. Each directive below explains why it exists. */
export function buildCsp({ nonce, apiBaseUrl, isDev }: CspOptions): string {
  const api = originOf(apiBaseUrl);
  const directives = [
    // Anything not listed below may only come from our own site.
    "default-src 'self'",
    // Scripts: only those with THIS request's nonce. 'strict-dynamic' lets those
    // trusted scripts load the page's other chunks; host lists and inline
    // scripts without the nonce are ignored. No 'unsafe-inline' in any mode.
    `script-src 'self' 'nonce-${nonce}' 'strict-dynamic'${isDev ? " 'unsafe-eval'" : ""}`,
    // Styles: our CSS files plus nonce-tagged <style> tags from Next.js.
    `style-src 'self' 'nonce-${nonce}'`,
    // Images: own files and small inline data: images (favicon/SVG); nothing remote.
    "img-src 'self' data:",
    // Fonts are self-hosted by next/font (no request to Google from the browser).
    "font-src 'self'",
    // fetch()/XHR: our own origin and the FastAPI backend only. A script that
    // somehow ran could not send data to any other host.
    `connect-src 'self'${api ? ` ${api}` : ""}`,
    // No <object>/<embed> plugins, no <base> tag rewriting relative URLs.
    "object-src 'none'",
    "base-uri 'none'",
    // The page has no forms that submit elsewhere.
    "form-action 'self'",
    // No other site may show this page in a frame (clickjacking).
    "frame-ancestors 'none'",
  ];
  // Upgrade http:// sub-requests to https:// only when the deployment itself
  // uses HTTPS; on local http development it would break the local API.
  if (!isDev && api?.startsWith("https://")) {
    directives.push("upgrade-insecure-requests");
  }
  return directives.join("; ");
}
