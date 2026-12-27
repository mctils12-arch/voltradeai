// The map page's auto-hiding controls (lib/chromeAutoHide.ts): a ref callback
// for the page root. Attaches on mount, tears down on unmount.
import { useCallback, useRef } from "react";
import { attachChromeAutoHide } from "@/lib/chromeAutoHideDom";

export function useChromeAutoHide(): (el: HTMLElement | null) => void {
  const off = useRef<(() => void) | null>(null);
  return useCallback((el: HTMLElement | null) => {
    off.current?.();
    off.current = el ? attachChromeAutoHide(el) : null;
  }, []);
}
