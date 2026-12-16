import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import HeroInstall from './HeroInstall';

// The logo, watching whatever `getTarget` returns (viewport coordinates). Drawn on the logo's own
// grid (public/eye-logo-black.svg).
const MAX_OFFSET = 24;
type Point = { x: number; y: number };

const Eye = ({ getTarget, className = '' }: { getTarget: () => Point | null; className?: string }) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const pupilRef = useRef<SVGCircleElement>(null);

  // One rAF loop eases the pupil toward its target and writes straight to the DOM, so following it
  // never re-renders React.
  useEffect(() => {
    let raf = 0;
    const pos = { x: 0, y: 0 };
    const tick = () => {
      const target = getTarget();
      const rect = svgRef.current?.getBoundingClientRect();
      if (target && rect) {
        const dx = target.x - (rect.left + rect.width / 2);
        const dy = target.y - (rect.top + rect.height / 2);
        const angle = Math.atan2(dy, dx);
        const distance = Math.min(MAX_OFFSET, Math.hypot(dx, dy) / 8);
        pos.x += (Math.cos(angle) * distance - pos.x) * 0.18;
        pos.y += (Math.sin(angle) * distance - pos.y) * 0.18;
        pupilRef.current?.setAttribute('cx', String(pos.x));
        pupilRef.current?.setAttribute('cy', String(pos.y));
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [getTarget]);

  return (
    <svg ref={svgRef} viewBox="-50 -50 100 100" aria-hidden="true" className={className}>
      <circle r="45" fill="none" stroke="currentColor" strokeWidth="10" />
      <circle ref={pupilRef} r="12" fill="currentColor" />
    </svg>
  );
};

const SUBLINE = 'Observer monitors with a local model.\nYou get more out of your AI subscription.';

/** How long to wait before typing character `i` of the subline. */
const typingDelay = (i: number) => {
  if (i === 0) return 400;
  const before = SUBLINE[i - 1];
  if (before === '\n' || before === '.') return 200;
  return 26 + Math.random() * 30;
};

/** `text` typed up to `count` characters. The rest is laid out but invisible, so lines break where
 *  they will end up and nothing moves while it types. Screen readers get the whole text at once. */
const Typed = ({ text, count, caret, blink }: { text: string; count: number; caret: RefObject<HTMLSpanElement>; blink: boolean }) => (
  <>
    <span className="sr-only">{text}</span>
    <span aria-hidden="true" className="whitespace-pre-line">
      {text.slice(0, count)}
      {/* A new element per character: Safari lays a reused caret out in the right place but keeps
          painting it where it started, until the blink begins. */}
      <span key={count} className="relative">
        <span
          ref={caret}
          className="absolute left-[0.08em] top-[0.1em] h-[1em] w-[0.5em] bg-current"
          style={{ animation: blink ? 'observer-cursor-blink 1s step-end infinite' : undefined }}
        />
      </span>
      <span className="invisible">{text.slice(count)}</span>
    </span>
  </>
);

const ObserverLanding = () => {
  const [typed, setTyped] = useState(() => window.matchMedia('(prefers-reduced-motion: reduce)').matches ? SUBLINE.length : 0);
  const caretRef = useRef<HTMLSpanElement>(null);
  const pointerRef = useRef<Point | null>(null);
  const typingRef = useRef(true);

  useEffect(() => {
    if (typed >= SUBLINE.length) {
      // Hold the last word a moment before looking back at the pointer.
      const t = window.setTimeout(() => { typingRef.current = false; }, 900);
      return () => window.clearTimeout(t);
    }
    const t = window.setTimeout(() => setTyped(n => n + 1), typingDelay(typed));
    return () => window.clearTimeout(t);
  }, [typed]);

  useEffect(() => {
    const onMove = (e: PointerEvent) => { pointerRef.current = { x: e.clientX, y: e.clientY }; };
    window.addEventListener('pointermove', onMove, { passive: true });
    return () => window.removeEventListener('pointermove', onMove);
  }, []);

  // The eye reads along while the text types, then follows the pointer.
  const getTarget = useCallback((): Point | null => {
    if (typingRef.current && caretRef.current) {
      const r = caretRef.current.getBoundingClientRect();
      return { x: r.left, y: r.top + r.height / 2 };
    }
    return pointerRef.current;
  }, []);

  return (
    <div className="px-6 pt-12 pb-24 md:pt-12 md:pb-32 flex flex-col items-center text-center">
      <Eye getTarget={getTarget} className="w-24 h-24 md:w-32 md:h-32" />
      <h1 className="mt-10 md:mt-12 max-w-4xl font-medium tracking-[-0.04em] leading-[1.05] text-balance text-[clamp(2.4rem,5.6vw,4.25rem)]">
        Your agent shouldn’t burn tokens waiting
      </h1>
      <p className="mt-6 font-mono text-sm sm:text-base md:text-lg leading-relaxed text-neutral-500">
        <Typed text={SUBLINE} count={typed} caret={caretRef} blink={typed >= SUBLINE.length} />
      </p>
      <div className="mt-12 md:mt-14 w-full flex justify-center">
        <HeroInstall />
      </div>
    </div>
  );
};

export default ObserverLanding;
