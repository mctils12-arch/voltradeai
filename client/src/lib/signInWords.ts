// What the sign-in page says after "Send reset link".
export const RESET_SENT = "If an account uses this email, a link is on its way.";

/** Sent only when the server said so; any other answer is shown as what it is. */
export function resetAnswer(httpOk: boolean, body: unknown): { sent: true } | { sent: false; error: string } {
  const b = (body ?? {}) as { ok?: unknown; error?: unknown };
  if (httpOk && b.ok === true) return { sent: true };
  return { sent: false, error: typeof b.error === "string" && b.error ? b.error : "Reset failed" };
}
