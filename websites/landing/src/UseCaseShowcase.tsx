// Who uses Observer: three big wheels, "Engineers tell their agent: When … then …", spinning through
// everyone Observer is for, with each pair's live demo underneath.
//
// Everything here comes from the ground truth (dataset/groundTruth.ts, via
// scripts/sync-showcase.mjs): the pairs are the ones the MCP e2e suite tests, and the stage runs the
// same demo pages in an iframe. The demos are same-origin, so we hook `__e2eReport` on the iframe to
// learn when each one reaches its moment, exactly like the suite does, and fire the Then there.

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { SquareTerminal, ChevronLeft, ChevronRight, ExternalLink } from 'lucide-react';
import data from './generated/showcase.json';
import { AGENT_CASES } from './agentCases';

interface Pair { id: string; who: string; file: string; query: string; when: string; then: string; did: string }

const PAIRS: Pair[] = data.items.filter(p => AGENT_CASES[p.id]).map(p => ({ ...p, ...AGENT_CASES[p.id] }));

// Demos are laid out as full browser windows; we render them at this size and scale to fit.
const STAGE_W = 1280;
const STAGE_H = 800;
// How long each demo runs before its moment, how long the Then stays up, and the longest we wait
// for a demo that plays its own media (a meeting, a video) before showing the Then anyway.
const RUN_MS = 8000;
const SHOW_MS = 3800;
const MAX_WAIT_MS = RUN_MS + 6000;
// The "open in new tab" link runs the demo on its own at the suite's shortest timing.
const LIVE_MS = 120000;

const wrap = (i: number) => ((i % PAIRS.length) + PAIRS.length) % PAIRS.length;

const EASE_OUT = 'cubic-bezier(.16,1,.3,1)';
const reducedMotion = () => typeof window !== 'undefined' && !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

/** One line of text that swaps phrase by phrase. Each word sits in its own clipped slot and rises
 *  into place a beat after the one before it; the outgoing phrase leaves the same way, upward
 *  (or downward when going back), so there is only ever one crisp phrase on screen. */
const Wheel = ({ items, index, delay = 0, className = '' }: { items: string[]; index: number; delay?: number; className?: string }) => {
  const n = items.length;
  // How much each item has to shrink to fit the line's width (on a phone, the long ones do).
  const ref = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState<number[]>(() => items.map(() => 1));
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setFit([...el.children].map(c => Math.min(1, el.clientWidth / Math.max(1, (c as HTMLElement).scrollWidth))));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [items]);
  const still = reducedMotion();
  return (
    <div ref={ref} className="relative h-[1.3em]" aria-live="polite">
      {items.map((text, i) => {
        // Which side of the current phrase this one is on: it waits below, or has left above.
        let k = i - index;
        if (k > n / 2) k -= n;
        if (k < -n / 2) k += n;
        const side = Math.sign(k);
        const words = text.split(' ');
        return (
          <span
            key={i}
            aria-hidden={k !== 0}
            className={`absolute left-0 top-0 whitespace-nowrap leading-[1.3] ${className}`}
            style={{ transform: `scale(${fit[i]})`, transformOrigin: 'left center', pointerEvents: k === 0 ? 'auto' : 'none' }}
          >
            {words.map((w, j) => {
              // Entering words stagger left to right; leaving words go together, a touch faster.
              const d = k === 0 ? delay + 120 + j * 55 : delay + j * 25;
              return (
                <span key={j} className="inline-block overflow-hidden align-top pb-[0.08em] -mb-[0.08em]">
                  <span
                    className="inline-block will-change-transform"
                    style={{
                      transform: `translateY(${side * 105}%)`,
                      opacity: k === 0 ? 1 : 0,
                      transition: still ? 'none' : `transform ${k === 0 ? 900 : 550}ms ${EASE_OUT} ${d}ms, opacity ${k === 0 ? 500 : 350}ms ease ${d}ms`,
                    }}
                  >
                    {w}
                  </span>
                  {j < words.length - 1 && ' '}
                </span>
              );
            })}
          </span>
        );
      })}
    </div>
  );
};

type Phase = 'running' | 'fired';

const UseCaseShowcase = () => {
  const [index, setIndex] = useState(0);
  const [runId, setRunId] = useState(0);
  const [phase, setPhase] = useState<Phase>('running');
  const [loaded, setLoaded] = useState(false);
  const [hover, setHover] = useState(false);
  const [visible, setVisible] = useState(false);
  const [scale, setScale] = useState(0.5);
  const [firedAt, setFiredAt] = useState(0);

  const pair = PAIRS[index];
  const whos = useMemo(() => PAIRS.map(p => `${p.who} tell their agent:`), []);
  const whens = useMemo(() => PAIRS.map(p => `When ${p.when},`), []);
  const thens = useMemo(() => PAIRS.map(p => `then ${p.then}.`), []);

  const sectionRef = useRef<HTMLElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const frameRef = useRef<HTMLIFrameElement>(null);

  // Scale the fixed-size demo window to the stage's width.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setScale(e.contentRect.width / STAGE_W));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Only run demos while the section is on screen.
  useEffect(() => {
    const el = sectionRef.current;
    if (!el) return;
    const io = new IntersectionObserver(([e]) => setVisible(e.isIntersecting), { threshold: 0.25 });
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const go = (i: number) => { setIndex(wrap(i)); setRunId(r => r + 1); };

  useEffect(() => { setPhase('running'); setLoaded(false); }, [index, runId]);

  const src = useMemo(() => {
    const q = new URLSearchParams(pair.query);
    q.set('muted', '1'); // the meeting and the video are here to be seen, not heard
    return `/demos/${pair.file}?${q}`;
  }, [pair]);

  // Once the demo is loaded and in view, start it; its moment fires the Then.
  useEffect(() => {
    if (!loaded || !visible || phase !== 'running') return;
    const win = frameRef.current?.contentWindow as (Window & { demo?: any; __e2eReport?: (e: any) => void }) | null;
    if (!win?.demo) return;
    const fire = () => { setPhase('fired'); setFiredAt(Date.now()); };
    win.__e2eReport = e => { if (e.type === 'trigger') fire(); };
    if (!win.demo.startedAt) win.demo.start(RUN_MS);
    const fallback = window.setTimeout(fire, MAX_WAIT_MS);
    return () => window.clearTimeout(fallback);
  }, [loaded, visible, phase]);

  // After the Then has been up a while, spin to the next pair (not while someone's hovering).
  useEffect(() => {
    if (phase !== 'fired' || hover || !visible) return;
    const t = window.setTimeout(() => go(index + 1), Math.max(600, SHOW_MS - (Date.now() - firedAt)));
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, hover, visible, firedAt, index]);

  const liveSrc = `${src}&autostart=${LIVE_MS}`;

  return (
    <section
      id="use-cases"
      aria-label="Who uses Observer"
      ref={sectionRef}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      className="py-8 md:py-12 scroll-mt-4"
    >
      <div className="mx-auto px-6 max-w-5xl">
        {/* Who, then what they'd say: "Engineers tell their agent: When … then …" */}
        <div className="font-medium tracking-[-0.035em] text-[clamp(1.1rem,4vw,2.6rem)] leading-none">
          <Wheel items={whos} index={index} className="text-neutral-400" />
          <Wheel items={whens} index={index} delay={60} />
          <Wheel items={thens} index={index} delay={180} />
        </div>

        {/* The demo, live. */}
        <div className="mt-8 md:mt-12 rounded-[20px] md:rounded-[32px] bg-neutral-100 p-2.5 md:p-10">
          <div className="rounded-xl shadow-[0_0_0_1px_rgba(0,0,0,0.08),0_20px_50px_-20px_rgba(0,0,0,0.25)]">
            <div ref={stageRef} className="relative w-full overflow-hidden rounded-xl bg-white" style={{ height: STAGE_H * scale }}>
              <iframe
                key={`${src}-${runId}`}
                ref={frameRef}
                src={src}
                title={`Demo: when ${pair.when}`}
                allow="autoplay"
                tabIndex={-1}
                onLoad={() => setLoaded(true)}
                style={{ width: STAGE_W, height: STAGE_H, transform: `scale(${scale})`, transformOrigin: 'top left', border: 0 }}
                className={`transition-opacity duration-500 ${loaded ? 'opacity-100' : 'opacity-0'}`}
              />
              {/* It's a picture of a job, not a playground. */}
              <div className="absolute inset-0" />

              {/* The Then, firing. */}
              <div
                className="absolute top-3 right-3 sm:top-4 sm:right-4 w-[min(22rem,calc(100%-1.5rem))] rounded-[18px] bg-white text-neutral-900 p-2.5 pr-4 flex gap-3 items-center shadow-[0_0_0_1px_rgba(13,19,33,0.06),0_2px_4px_rgba(13,19,33,0.06),0_24px_48px_-12px_rgba(13,19,33,0.45)]"
                style={{
                  opacity: phase === 'fired' ? 1 : 0,
                  transform: phase === 'fired' ? 'none' : 'translateY(-14px) scale(0.94)',
                  transformOrigin: 'top center',
                  transition: phase === 'fired'
                    ? 'transform 650ms cubic-bezier(.34,1.45,.64,1), opacity 220ms ease'
                    : 'transform 300ms ease, opacity 200ms ease',
                  pointerEvents: phase === 'fired' ? 'auto' : 'none',
                }}
              >
                <span className="w-10 h-10 shrink-0 rounded-[12px] bg-neutral-900 grid place-items-center">
                  <SquareTerminal className="w-5 h-5 text-white" strokeWidth={2.25} />
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2 text-[11px] leading-4 text-neutral-500">
                    <span className="font-medium">Your agent</span>
                    <span>now</span>
                  </div>
                  <div className="text-[15px] font-medium leading-5 tracking-[-0.01em] truncate">{pair.did}</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Which case this is, and the way to the others. */}
        <div className="mt-4 md:mt-5 grid grid-cols-[1fr_auto_1fr] items-center text-sm text-neutral-500">
          <div className="col-start-2 flex items-center">
            <button onClick={() => go(index - 1)} aria-label="Previous" className="p-2 rounded-full hover:text-neutral-900 hover:bg-neutral-100 transition-colors"><ChevronLeft className="w-5 h-5" /></button>
            {PAIRS.map((p, i) => (
              <button key={p.id} onClick={() => go(i)} aria-label={p.who} aria-current={i === index} className="group px-1 py-3">
                <span className={`block h-1.5 rounded-full transition-all duration-500 ${i === index ? 'w-6 bg-neutral-900' : 'w-1.5 bg-neutral-300 group-hover:bg-neutral-500'}`} />
              </button>
            ))}
            <button onClick={() => go(index + 1)} aria-label="Next" className="p-2 rounded-full hover:text-neutral-900 hover:bg-neutral-100 transition-colors"><ChevronRight className="w-5 h-5" /></button>
          </div>
          <a
            href={liveSrc}
            target="_blank"
            rel="noopener"
            aria-label="Open this demo in a new tab"
            title="Open this demo in a new tab. It ends after 2 minutes."
            className="justify-self-end flex items-center gap-1.5 py-2 hover:text-neutral-900 transition-colors"
          >
            <span className="hidden sm:inline">Open in new tab</span><ExternalLink className="w-4 h-4" />
          </a>
        </div>
      </div>
    </section>
  );
};

export default UseCaseShowcase;
