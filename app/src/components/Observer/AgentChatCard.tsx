// src/components/Observer/AgentChatCard.tsx
//
// Places an agent's live card in the chat transcript, and keeps it in the chat window once
// the conversation scrolls past it: the card sticks to the top of the transcript as a one-line
// bar (status, countdown, last word, video thumbnail) and unfolds again on tap, or when the
// user scrolls back up to it.
//
// Two siblings, both direct children of the scroll container (sticky only holds within its
// parent, so a wrapper would unstick the card as soon as that wrapper scrolled away):
//   - a zero-height sticky anchor the card overflows from, so folding it moves nothing
//   - a spacer holding the card's full height in the flow, so the transcript never jumps

import React, { useCallback, useEffect, useRef, useState } from 'react';
import type { CompleteAgent } from '@utils/agent_database';
import type { StreamState } from '@utils/streamManager';
import AgentLiveCard from './AgentLiveCard';

/** Height a pinned (folded) card takes, with its gap, when several are stacked. */
export const PINNED_CARD_HEIGHT = 58;
/** The card's height once fully folded: the one-line bar (52px) plus its border. */
const FOLDED_CARD_HEIGHT = 54;

interface AgentChatCardProps {
  agent: CompleteAgent;
  isRunning: boolean;
  isStarting: boolean;
  streams: StreamState;
  onToggle: (agentId: string, isCurrentlyRunning: boolean) => void;
  onSelectAgent?: (agentId: string) => void;
  scrollerRef: React.RefObject<HTMLElement>;
  /** Place in the pinned stack, or null to let the card scroll away (e.g. it's stopped). */
  pinIndex: number | null;
  /** No place in the transcript (the agent wasn't started here): pinned at the top, always. */
  alwaysPinned?: boolean;
}

const AgentChatCard: React.FC<AgentChatCardProps> = ({ scrollerRef, pinIndex, alwaysPinned = false, ...card }) => {
  const canPin = pinIndex !== null;
  const anchorRef = useRef<HTMLDivElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const spacerRef = useRef<HTMLDivElement>(null);
  // How far the card has folded, in px: exactly how far it was scrolled past its stick line,
  // so while it sticks, its bottom edge keeps scrolling at the content's pace. Folded all the
  // way (collapse >= collapseTotal) it is the pinned bar.
  const [fold, setFold] = useState({ collapse: 0, total: 1 });
  // Rendered fold, not the measured one: the card's height follows what was rendered, and the
  // spacer may follow the card only while it is rendered at full height.
  const renderedCollapseRef = useRef(0);
  renderedCollapseRef.current = fold.collapse;
  const pinned = alwaysPinned || (canPin && fold.collapse >= fold.total);
  const [unfolded, setUnfolded] = useState(false);

  // Pinning again starts folded.
  useEffect(() => { if (!pinned) setUnfolded(false); }, [pinned]);

  // Unstuck, the anchor sits exactly on the spacer; stuck, it's below it by the overscroll.
  const update = useCallback(() => {
    const anchor = anchorRef.current;
    const spacer = spacerRef.current;
    if (alwaysPinned) return; // nothing to measure: always the bar
    const scroller = scrollerRef.current;
    // Hidden (the Observer tab under another tab is display:none): every rect reads 0, and
    // measuring that would "unpin" the card for nothing. Keep the state until it shows again.
    if (!anchor || !spacer || !scroller || scroller.clientHeight === 0) return;
    const overscroll = anchor.getBoundingClientRect().top - spacer.getBoundingClientRect().top;
    const total = Math.max(1, spacer.getBoundingClientRect().height - FOLDED_CARD_HEIGHT);
    const collapse = alwaysPinned ? total : canPin && overscroll > 1 ? Math.min(Math.round(overscroll), total) : 0;
    if (!Number.isFinite(collapse) || !Number.isFinite(total)) return;
    setFold(f => (f.collapse === collapse && f.total === total ? f : { collapse, total }));
  }, [canPin, alwaysPinned, scrollerRef]);

  // Sticky measures from inside the scroller's padding; pin flush with its top edge instead,
  // so no line of text shows above the card.
  const [scrollerPadding, setScrollerPadding] = useState(0);

  // The transcript can change without a scroll event, so re-check after every render too, on
  // the next frame: a state change straight from a layout effect that feeds back into its own
  // measurement would otherwise loop until React gives up.
  useEffect(() => {
    const id = requestAnimationFrame(update);
    return () => cancelAnimationFrame(id);
  });

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;
    scroller.addEventListener('scroll', update, { passive: true });
    const observer = new ResizeObserver(() => {
      setScrollerPadding(parseFloat(getComputedStyle(scroller).paddingTop) || 0);
      update();
    });
    observer.observe(scroller);
    return () => {
      scroller.removeEventListener('scroll', update);
      observer.disconnect();
    };
  }, [scrollerRef, update]);

  // The spacer follows the card's unfolded height only (0 = the tab is hidden).
  useEffect(() => {
    const el = cardRef.current;
    const spacer = spacerRef.current;
    if (!el || !spacer || alwaysPinned) return;
    const measure = () => {
      if (renderedCollapseRef.current === 0 && el.offsetHeight > 0) spacer.style.height = `${el.offsetHeight}px`;
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [alwaysPinned]);

  return (
    <>
      <div
        ref={anchorRef}
        className={`h-0 pointer-events-none [overflow-anchor:none] ${!canPin ? '' : unfolded ? 'sticky z-[21]' : 'sticky z-20'}`}
        style={canPin ? { top: (pinIndex ?? 0) * PINNED_CARD_HEIGHT - scrollerPadding } : undefined}
      >
        {/* Pinned on mobile, the card clears the fixed menu button (AppHeader). */}
        <div ref={cardRef} className={`pointer-events-auto max-w-[350px] ${alwaysPinned || fold.collapse > 0 ? 'max-md:ml-12' : ''} transition-[margin-left] duration-200`}>
          <AgentLiveCard {...card} pinned={pinned} unfolded={unfolded} onUnfold={setUnfolded} collapse={pinned ? 0 : fold.collapse} collapseTotal={fold.total} />
        </div>
      </div>
      <div ref={spacerRef} className="!mt-0" style={alwaysPinned ? { height: PINNED_CARD_HEIGHT } : undefined} aria-hidden />
    </>
  );
};

export default AgentChatCard;
