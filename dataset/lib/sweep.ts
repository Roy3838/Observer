// The sweep: drives every demo on a fake clock and screenshots it, labeled from its DOM.
//
//   pnpm sweep                       every UI in uis/index.ts
//   pnpm sweep ansys_mechanical      some of them
//   EPISODES=3 LOOP_MS=10000 pnpm sweep
//
// One episode = one run of a demo (an outcome, a seed, a viewport). Each episode is driven twice
// with the same seed: the first pass reads the page at every tick; the second replays it and
// screenshots the ticks an agent would have seen, one every LOOP_MS from a random start (an
// Observer agent's 10 s loop), so states show up as often as they do for a real agent ('loop').
// States the loop saw fewer than BOOST times get a few extra screenshots ('boost'), kept apart so
// an evaluation can leave them out. Each run also gets extra episodes, up to EXTRA_TO in all
// ('extra'): new seeds, screens and crops for the states a run ends on, which a few episodes
// can't give. They skip the loop and screenshot EXTRA_SHOTS ticks spread over each state, so
// they add variety without changing how often a state shows up on the loop. A tick is kept only if the reading at the screenshot matches
// the first pass and doesn't change across the screenshot (nothing moved while it was taken).
//
// Timings follow the MCP e2e suite (app/e2e/mcp.spec.ts): the job runs 2–6 min once started, and
// the agent keeps watching 15 s past the end (a notify agent stops at its alert, a loop or two
// later) or, on a run that only
// looks like an ending (blink, next_comp), as long as the run's tailMs says (the suite's 3 min).
//
// Writes out/moments/<ui>.jsonl (one line per screenshot) and out/raw/<ui>/<episode>/<tick>.png.

import { chromium, type Browser, type Page } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { initScript, LOOP_MS, rng, seedOf } from './page.ts';
import type { Box, Reading, UiSpec } from './spec.ts';
import { UIS } from '../uis/index.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const DEMOS = path.resolve(ROOT, '../app/e2e/demos');
const OUT = path.join(ROOT, 'out');

const EPISODES = Number(process.env.EPISODES ?? 3);     // per run (outcome)
const BOOST = Number(process.env.BOOST ?? 2);           // min screenshots per state per episode
const EXTRA_TO = Number(process.env.EXTRA_TO ?? 10);     // episodes per run, counting the extra ones
const EXTRA_SHOTS = Number(process.env.EXTRA_SHOTS ?? 4); // screenshots per state in an extra episode
const TICK_MS = Number(process.env.TICK_MS ?? 1000);
const BASE_SEED = Number(process.env.SEED ?? 1);

const VIEWPORTS = [[1024, 768], [1280, 800], [1440, 900], [1536, 864], [1920, 1080]] as const;

interface Tick {
  i: number;
  sampling?: Sampling;
  t: number;
  phase: 'hold' | 'run' | 'end';
  reading: Reading;
  dials: Record<string, Box | null>;
}

interface Episode {
  id: string;
  outcome: string;
  params?: string;
  seed: number;
  viewport: { w: number; h: number };
  dpr: number;
  durationMs: number;
  tailMs: number;
  startTime: number;
}

const asExpression = (fn: Function): string => {
  const src = fn.toString();
  return /^(async\s+)?(function\b|\(|[A-Za-z_$][\w$]*\s*=>)/.test(src) ? src : `function ${src}`;
};

/** The in-page expression for one tick: the spec's reading, the dial boxes, whether it triggered. */
function probeExpression(spec: UiSpec): string {
  return `(() => {
    const reading = (${asExpression(spec.read)})();
    const union = sel => {
      // "text:<sel>": the extent of what's rendered inside each element, not its (stretched) box.
      const text = sel.startsWith('text:'), css = text ? sel.slice(5) : sel;
      const boxes = __ds.$$(css).map(e => {
        const b = __ds.box(e);
        if (!b || !text) return b;
        const range = document.createRange(); range.selectNodeContents(e);
        const r = range.getBoundingClientRect();
        return r.width >= 1 && r.height >= 1 ? { x: r.x, y: r.y, w: r.width, h: r.height } : null;
      }).filter(Boolean);
      if (!boxes.length) return null;
      const x = Math.max(0, Math.min(...boxes.map(b => b.x))), y = Math.max(0, Math.min(...boxes.map(b => b.y)));
      const r = Math.min(innerWidth, Math.max(...boxes.map(b => b.x + b.w))), btm = Math.min(innerHeight, Math.max(...boxes.map(b => b.y + b.h)));
      return r - x >= 1 && btm - y >= 1 ? { x, y, w: r - x, h: btm - y } : null;
    };
    const dials = {};
    for (const [name, sel] of Object.entries(${JSON.stringify(spec.dials)})) dials[name] = union(sel);
    return { reading, dials, triggered: !!(window.demo && window.demo.triggeredAt) };
  })()`;
}

const round = (v: unknown): unknown =>
  typeof v === 'number' ? Math.round(v * 10) / 10
    : Array.isArray(v) ? v.map(round)
    : v && typeof v === 'object' ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, round(x)]))
    : v;
const same = (a: unknown, b: unknown) => JSON.stringify(round(a)) === JSON.stringify(round(b));

/** Wait (in real time: CSS runs on the document timeline, not the fake clock) for transitions and finite animations. */
async function settle(page: Page) {
  await Promise.race([
    page.evaluate(() => Promise.all(document.getAnimations()
      // Transitions, and animations that end (a "pop" as a banner appears); not spinners.
      .filter(a => a.playState === 'running' && (a.constructor.name === 'CSSTransition'
        || (a.constructor.name === 'CSSAnimation' && Number.isFinite(a.effect?.getComputedTiming().endTime))))
      .map(a => a.finished.catch(() => undefined)))),
    new Promise(r => setTimeout(r, 3000)),
  ]);
}

/**
 * Drives one episode. Without `capture`, returns every tick. With it, screenshots those ticks
 * (checked against `expected`) and returns the kept ones.
 */
async function drive(
  browser: Browser, spec: UiSpec, ep: Episode,
  capture?: { ticks: Map<number, Sampling>; expected: Map<number, Tick>; dir: string; dropped: Record<string, number> },
): Promise<Tick[]> {
  const context = await browser.newContext({ viewport: { width: ep.viewport.w, height: ep.viewport.h }, deviceScaleFactor: ep.dpr });
  try {
    await context.addInitScript({ content: initScript(ep.seed) });
    const page = await context.newPage();
    // Paused before the page exists: no real time leaks in (install alone lets it flow), so both
    // passes see exactly the same timeline.
    await page.clock.install({ time: ep.startTime });
    await page.clock.pauseAt(ep.startTime + 1000);
    const query = new URLSearchParams({ outcome: ep.outcome, muted: '1' }).toString() + (ep.params ? `&${ep.params}` : '');
    await page.goto(`${pathToFileURL(path.join(DEMOS, spec.demo)).href}?${query}`, { waitUntil: 'load' });
    await page.evaluate(() => document.fonts.ready);

    const expr = probeExpression(spec);
    const probe = async () => page.evaluate(expr) as Promise<{ reading: Reading; dials: Record<string, Box | null>; triggered: boolean }>;
    const holdMs = spec.holdMs ?? 20_000, tailMs = ep.tailMs;
    const ticks: Tick[] = [];
    const lastCapture = capture ? Math.max(-1, ...capture.ticks.keys()) : 0;
    let t = 0, i = 0, started = false, triggeredAt: number | null = null;

    while (true) {
      if (capture) {
        // Replay: the same timeline as the first pass, screenshots at the chosen ticks.
        if (i > lastCapture) break;
        if (capture.ticks.has(i)) {
          await settle(page);
          const before = await probe();
          const want = capture.expected.get(i)!;
          const shot = path.join(capture.dir, `${i}.png`);
          await page.screenshot({ path: shot, type: 'png' });
          const after = await probe();
          const drop = !same(before.reading, want.reading) || !same(before.dials, want.dials) ? 'replay_mismatch'
            : !same(before.reading, after.reading) || !same(before.dials, after.dials) ? 'moved_during_shot' : null;
          if (drop) {
            capture.dropped[drop] = (capture.dropped[drop] ?? 0) + 1;
            if (process.env.DEBUG) console.log(`    ${drop} at tick ${i}:`, JSON.stringify(round({ want: [want.reading, want.dials], before: [before.reading, before.dials], after: [after.reading, after.dials] })));
            fs.rmSync(shot, { force: true });
          } else {
            ticks.push({ i, t, phase: want.phase, reading: before.reading, dials: before.dials, sampling: capture.ticks.get(i) });
          }
        }
      } else {
        await settle(page);  // as the replay does before its screenshot, so both read the same page
        const p = await probe();
        ticks.push({ i, t, phase: !started ? 'hold' : p.triggered ? 'end' : 'run', reading: p.reading, dials: p.dials });
        if (p.triggered && triggeredAt === null) triggeredAt = t;
      }

      if (!started && t >= holdMs) {
        await page.evaluate(ms => (window as any).demo.start(ms), ep.durationMs);
        started = true;
      }
      if (!capture && (triggeredAt !== null ? t - triggeredAt >= tailMs : t >= holdMs + ep.durationMs + 300_000)) break;  // a trigger can come minutes after the run (capcut stalled: 3 min)
      await page.clock.runFor(TICK_MS);
      t += TICK_MS;
      i++;
    }
    return ticks;
  } finally {
    await context.close();
  }
}

/** loop: on the agent's loop; boost: extra, for a rare state; extra: from an extra episode (off
 *  the loop); before: a boost's or an extra's partner one loop earlier (pairs). */
type Sampling = 'loop' | 'boost' | 'extra' | 'before';

/** The ticks an agent's loop sees (every LOOP_MS from a random start), plus a few for states it
 *  saw fewer than BOOST times, spread over the ticks that show them. */
function choose(ticks: Tick[], start: number, pairs: boolean, extra = false): Map<number, Sampling> {
  const step = Math.max(1, Math.round(LOOP_MS / TICK_MS));
  const offset = Math.floor(start * step);
  const chosen = new Map<number, Sampling>();
  if (!extra) for (const tk of ticks) if (tk.reading.state && tk.i >= offset && (tk.i - offset) % step === 0) chosen.set(tk.i, 'loop');
  const byState = new Map<string, Tick[]>();
  for (const tk of ticks) if (tk.reading.state) byState.set(tk.reading.state, [...(byState.get(tk.reading.state) ?? []), tk]);
  for (const list of byState.values()) {
    const have = list.filter(tk => chosen.has(tk.i)).length;
    const free = list.filter(tk => !chosen.has(tk.i));
    const n = Math.min((extra ? EXTRA_SHOTS : BOOST) - have, free.length);
    // Spread over the state's ticks, from a random phase (start) so extra episodes don't all pick the same moments.
    for (let k = 0; k < n; k++) chosen.set(free[Math.floor((k + (extra ? start : 0.5)) * free.length / n)].i, extra ? 'extra' : 'boost');
  }
  // Pair rows: each boosted screenshot also gets the one an agent would have saved a loop earlier.
  if (pairs) {
    const stated = new Set(ticks.filter(tk => tk.reading.state).map(tk => tk.i));
    for (const [i, how] of [...chosen]) if ((how === 'boost' || how === 'extra') && stated.has(i - step) && !chosen.has(i - step)) chosen.set(i - step, 'before');
  }
  return chosen;
}

async function sweepUi(browser: Browser, spec: UiSpec) {
  const rawDir = path.join(OUT, 'raw', spec.id);
  fs.rmSync(rawDir, { recursive: true, force: true });
  fs.mkdirSync(path.join(OUT, 'moments'), { recursive: true });
  const lines: string[] = [];
  const log: any = { ui: spec.id, episodes: [] };

  for (const run of spec.runs) {
    const regular = run.episodes ?? EPISODES;
    for (let e = 0; e < Math.max(regular, EXTRA_TO); e++) {
      const extra = e >= regular;
      const seed = seedOf(BASE_SEED, spec.id, run.outcome, run.params ?? '', e);
      const r = rng(seed);
      // The e2e suite's window (1280×800, DPR 1) most of the time; other screens the rest.
      const [w, h] = r() < 0.6 ? [1280, 800] : VIEWPORTS[Math.floor(r() * VIEWPORTS.length)];
      const [dmin, dmax] = spec.durationMs ?? [120_000, 360_000];
      const day = Date.UTC(2026, 0, 1) + Math.floor(r() * 330) * 864e5;
      const ep: Episode = {
        id: `${run.outcome}${run.params ? `-${run.params.replace(/\W+/g, '_')}` : ''}-${extra ? 'x' : 'e'}${e}`,
        outcome: run.outcome, params: run.params, seed,
        viewport: { w, h }, dpr: r() < 0.8 ? 1 : 2,
        durationMs: Math.round(dmin + r() * (dmax - dmin)),
        tailMs: run.tailMs ?? spec.tailMs ?? 15_000,
        startTime: day + Math.floor((13 + r() * 16) * 3600e3), // 7am–11pm in UTC-6
      };

      const ticks = await drive(browser, spec, ep);
      const unknown = ticks.filter(tk => !tk.reading.state).length;
      const bad = ticks.filter(tk => tk.reading.state && !spec.states.includes(tk.reading.state));
      if (bad.length) throw new Error(`${spec.id}: read() returned undeclared state "${bad[0].reading.state}"`);
      const triggered = ticks.some(tk => tk.phase === 'end');

      const dir = path.join(rawDir, ep.id);
      fs.mkdirSync(dir, { recursive: true });
      const dropped: Record<string, number> = {};
      const chosen = choose(ticks, r(), !!spec.pairs?.length, extra);
      const kept = await drive(browser, spec, ep, { ticks: chosen, expected: new Map(ticks.map(tk => [tk.i, tk])), dir, dropped });

      for (const tk of kept) {
        lines.push(JSON.stringify({
          id: `${spec.id}/${ep.id}/${tk.i}`, ui: spec.id, episode: ep, t: tk.t, phase: tk.phase, sampling: tk.sampling,
          state: tk.reading.state, values: tk.reading.values ?? {}, items: tk.reading.items ?? {}, dials: tk.dials,
          image: path.relative(OUT, path.join(dir, `${tk.i}.png`)),
        }));
      }
      const states: Record<string, number> = {};
      for (const tk of ticks) if (tk.reading.state) states[tk.reading.state] = (states[tk.reading.state] ?? 0) + 1;
      log.episodes.push({ id: ep.id, ticks: ticks.length, unknown, triggered, states, chosen: chosen.size, kept: kept.length, dropped });
      console.log(`  ${spec.id} ${ep.id}: ${ticks.length} ticks${triggered ? '' : ' (NO TRIGGER)'}, ${kept.length}/${chosen.size} kept`
        + `${Object.keys(dropped).length ? ` dropped ${JSON.stringify(dropped)}` : ''}${unknown ? `, ${unknown} unknown` : ''} · ${JSON.stringify(states)}`);
    }
  }
  fs.writeFileSync(path.join(OUT, 'moments', `${spec.id}.jsonl`), lines.join('\n') + '\n');
  fs.mkdirSync(path.join(OUT, 'logs'), { recursive: true });
  fs.writeFileSync(path.join(OUT, 'logs', `${spec.id}.sweep.json`), JSON.stringify(log, null, 2));
}

const wanted = process.argv.slice(2);
const specs = wanted.length ? UIS.filter(s => wanted.includes(s.id)) : UIS;
if (wanted.length && specs.length !== wanted.length) throw new Error(`unknown UI: ${wanted.filter(w => !UIS.some(s => s.id === w)).join(', ')}`);

const browser = await chromium.launch();
try {
  for (const spec of specs) {
    console.log(`${spec.id} (${spec.demo})`);
    await sweepUi(browser, spec);
  }
} finally {
  await browser.close();
}
