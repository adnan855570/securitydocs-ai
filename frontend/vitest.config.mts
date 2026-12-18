// Vitest configuration (as in node_modules/next/dist/docs/01-app/02-guides/testing/vitest.md).
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  // Understand the "@/..." import alias from tsconfig.json (built into Vite 8).
  resolve: { tsconfigPaths: true },
  test: {
    // jsdom: a simulated browser DOM inside Node, so components can render.
    environment: "jsdom",
    setupFiles: ["./vitest.setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    // Never let a test talk to a real server: every fetch is mocked per test.
    restoreMocks: true,
  },
});
