// What every demo page gets before its own scripts run (context.addInitScript):
//   - Math.random seeded per episode, so a replay of the episode draws the same numbers
//   - `__ds`, the helpers a spec's read() uses
//   - `__name`, which tsx/esbuild's keepNames inserts into functions we serialize into the page

export interface Ds {
  $(selector: string): Element | null;
  $$(selector: string): Element[];
  /** Text content with whitespace collapsed; '' when the element is missing. */
  text(target: string | Element | null | undefined): string;
  /** The element's box in viewport CSS pixels, or null when it's missing, empty or hidden. */
  box(target: string | Element | null | undefined): { x: number; y: number; w: number; h: number } | null;
}

declare global {
  // eslint-disable-next-line no-var
  var __ds: Ds;
}

export const initScript = (seed: number): string => `(() => {
  let a = ${seed >>> 0};
  Math.random = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  window.__name = (f) => f;
  const el = t => typeof t === 'string' ? document.querySelector(t) : (t || null);
  window.__ds = {
    $: s => document.querySelector(s),
    $$: s => [...document.querySelectorAll(s)],
    text: t => ((el(t) && el(t).textContent) || '').replace(/\\s+/g, ' ').trim(),
    box: t => {
      const e = el(t);
      if (!e) return null;
      const st = getComputedStyle(e);
      if (st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) return null;
      const r = e.getBoundingClientRect();
      if (r.width < 1 || r.height < 1) return null;
      return { x: r.x, y: r.y, w: r.width, h: r.height };
    },
  };
})();`;

/** An agent's loop interval: the sweep screenshots one every LOOP_MS, and a pair row's two
 *  screenshots are one LOOP_MS apart (the crop the agent saved to $IMEMORY last loop). */
export const LOOP_MS = Number(process.env.LOOP_MS ?? 10_000);

/** Deterministic PRNG for the Node side (episode parameters, crops). */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A stable 32-bit seed from strings and numbers. */
export function seedOf(...parts: (string | number)[]): number {
  let h = 2166136261;
  for (const c of parts.join('|')) {
    h ^= c.charCodeAt(0);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}
