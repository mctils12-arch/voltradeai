// A page that needs an account (2026-12-28). Signed out, the visitor goes to the
// sign-in page and comes back here, map view and all. The data itself is refused by
// the server (server/accountGate.ts); this only spares people a page of refusals.
import { useEffect, useRef, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { useLocation } from "wouter";
import { apiRequest, retryTransient } from "@/lib/queryClient";
import { signInHref } from "@/lib/account";

export interface Me { authenticated: boolean; email?: string; isOwner?: boolean; tier?: string }

export function useMe(watch = false) {
  return useQuery<Me>({
    queryKey: ["/api/auth/me"],
    queryFn: async () => (await apiRequest("GET", "/api/auth/me")).json(),
    staleTime: 60_000,
    retry: retryTransient,
    // a sign-in that ends while the map is open is noticed within minutes, or on coming back to the tab
    refetchInterval: watch ? 5 * 60_000 : false,
    refetchOnWindowFocus: watch ? "always" : false,
  });
}

/** leave: a page with no sign-in view of its own goes to the sign-in page when its session ends */
export function RequireAccount({ children, leave = false }: { children: (me: Me) => ReactNode; leave?: boolean }) {
  const { data, isLoading, isError, refetch } = useMe(true);
  const [, navigate] = useLocation();
  // once in, an ended session is the page's own business: the map keeps its place under the sign-in view
  const wasIn = useRef(false);
  if (data?.authenticated) wasIn.current = true;
  const sendAway = !!data && !data.authenticated && (leave || !wasIn.current);
  useEffect(() => {
    if (!sendAway) return;
    const { pathname, search, hash } = window.location;
    navigate(signInHref(pathname + search + hash, false, wasIn.current), { replace: true });
  }, [sendAway, navigate]);

  if (data && !sendAway) return <>{children(data)}</>;
  return (
    <div className="vt-acct-wait" role="status">
      {isError && !isLoading ? (
        <>
          <p>The site didn&rsquo;t answer.</p>
          <button type="button" className="vt-acct-btn" onClick={() => void refetch()}>Try again</button>
        </>
      ) : <span className="vt-acct-wait-bar" aria-label="Loading" />}
    </div>
  );
}
