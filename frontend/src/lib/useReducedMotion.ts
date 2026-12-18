"use client";

import { useEffect, useState } from "react";

const QUERY = "(prefers-reduced-motion: reduce)";

/**
 * React hook: true when the visitor asked the operating system to reduce motion.
 *
 * useState holds the current value; useEffect subscribes to changes after the
 * component is on screen (window does not exist during server rendering) and
 * returns a cleanup function that unsubscribes when the component goes away.
 */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    // Older browsers / test environments may not implement matchMedia.
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const media = window.matchMedia(QUERY);
    const update = () => setReduced(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  return reduced;
}
