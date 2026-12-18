import { connection } from "next/server";

import { ResearchWorkspace } from "@/components/ResearchWorkspace";

/**
 * The single page of SecurityDocs AI. It renders on the server as a shell;
 * ResearchWorkspace is a Client Component ("use client") because it holds
 * interactive state (the question, the answer, the quota).
 *
 * Step 14: `await connection()` makes Next.js render this page for each
 * request instead of once at build time. That is required for the nonce-based
 * Content-Security-Policy (src/proxy.ts): every response gets a fresh nonce,
 * and Next.js stamps it on its <script> tags while rendering.
 */
export default async function Home() {
  await connection();
  return <ResearchWorkspace />;
}
