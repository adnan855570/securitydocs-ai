import type { Metadata, Viewport } from "next";
// next/font/google downloads the fonts at build time and serves them from our
// own site: no request to Google from the visitor's browser.
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

// Each font call returns class names; `variable` exposes it as a CSS variable
// that globals.css maps to Tailwind's font-sans / font-mono.
const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "SecurityDocs AI",
  description:
    "A grounded cybersecurity standards research assistant for querying NIST and CISA guidance with source-backed answers.",
};

export const viewport: Viewport = {
  themeColor: "#070A0F",
  colorScheme: "dark",
};

/** Root layout: wraps every page (here only "/") with fonts and base styles. */
export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="min-h-full bg-canvas text-ink">{children}</body>
    </html>
  );
}
