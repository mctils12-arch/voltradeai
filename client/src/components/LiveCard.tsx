// The parts of an open card whose words change while it is open: each draws from lib/liveCard's store, so a new height
// or speed redraws these few lines and not the map page around them.
import { useSyncExternalStore, type ReactNode } from "react";
import { liveCards, type LiveCardLike } from "@/lib/liveCard";

export function LiveCard<T extends LiveCardLike>({ card, children }: { card: T; children: (now: T) => ReactNode }) {
  const now = useSyncExternalStore(liveCards.subscribe, () => liveCards.face(card), () => card);
  return <>{children(now)}</>;
}
