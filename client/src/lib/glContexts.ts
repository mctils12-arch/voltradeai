// The 3D drawing surfaces a page holds, and giving them back.
//
// A browser allows about 16 at once on a computer and 8 on a phone. Past that it takes the OLDEST away, and the oldest is
// the map. Removing a canvas from the page does not give its surface back: that waits for the browser's own clean-up, which
// may be minutes away. So a surface that is done is handed back at once, and the ones in use are counted here.
//
// Hermetic. `npx tsx --test client/src/lib/glContexts.test.ts`.

type Gl = Pick<WebGLRenderingContext, "getExtension">;
const held = new Map<object, string>();

export function holdGl(gl: Gl, what: string): void { held.set(gl, what); }
/** Frees the surface now. What listens for "context lost" on its canvas hears it, so mark yourself disposed first. */
export function releaseGl(gl: Gl | null | undefined): void {
  if (!gl) return;
  held.delete(gl);
  try { gl.getExtension("WEBGL_lose_context")?.loseContext(); } catch { /* already gone */ }
}
/** What this page holds beside the map itself. */
export const heldGl = (): string[] => Array.from(held.values());
