// What a UI spec is: one demo page in app/e2e/demos/, read through its DOM.
//
// The sweep (sweep.ts) drives the demo on a fake clock and, at every tick, runs the spec's
// `read()` in the page. `read()` says what the page shows right now: its `state` (one of
// `states`), any numbers (`values`), and where the things questions ask about are (`items`).
// The labeler (label.ts) cuts crops around the dials and answers every question whose dial is
// fully in the crop, from that reading. A question that can't be answered from the crop (the
// item it asks about is cut in half, or the state isn't one it answers for) is left out.

import type { Question } from '../../app/src/utils/localLlm/systemOne.ts';

export type { Question };

/** A box in CSS pixels of the viewport. */
export interface Box { x: number; y: number; w: number; h: number }

/** What `read()` returns: one reading of the page. */
export interface Reading {
  /** What the page shows, one of the spec's `states`; null when it can't say (skip the tick). */
  state: string | null;
  values?: Record<string, number | string | boolean | null>;
  /** Things a question can ask about anywhere in the crop: a row, a badge. Missing = not on the page. */
  items?: Record<string, Box | null>;
}

/** What a question's `answer` sees for one crop. */
export interface Frame {
  state: string;
  values: Record<string, number | string | boolean | null>;
  /** Whether an item is in the crop: true (fully), false (not at all, or not on the page),
   *  null (cut by the crop's edge: can't tell, so the question is skipped). */
  sees(item: string): boolean | null;
}

/** noul: 'yes' | 'no'. choice: one of the criteria's labels. score: a level index. null: skip. */
export type Label = string | number | null;

export interface QuestionSpec {
  /** Unique within the UI: 'status_running'. */
  id: string;
  /** The dial this question reads: crops for it always contain the whole dial. */
  dial: string;
  /** Exactly what the decision model gets (System One question). */
  q: Question;
  /** Other wordings of q.instructions with the same answer on every frame. */
  paraphrases?: string[];
  /** The e2e scenario whose MCP-written question this is, word for word (dataset/onejev-*.tar.gz). */
  e2e?: string;
  answer(f: Frame): Label;
}

/**
 * A question about two screenshots of the same crop, one agent loop apart: the agent's current crop
 * ($SCREEN, <image:1>) and the one it saved last loop ($IMEMORY, <image:2>), as System One orders
 * them (screen → camera → imemory). "Are these two images the same…?", "Has the percentage moved?":
 * what a change watcher (Find My) or a stall watcher (an export stuck at 62%) asks.
 */
export interface PairSpec {
  /** Unique among the UI's questions and pairs. */
  id: string;
  dial: string;
  q: Question;
  paraphrases?: string[];
  e2e?: string;
  answer(now: Frame, before: Frame): Label;
}

export interface Run {
  /** The demo's ?outcome= value. */
  outcome: string;
  /** Other query params, e.g. 'timer=200'. */
  params?: string;
  /** How long to keep watching after demo.trigger(), ms. A run whose ending only looks like one
   *  (blink, next_comp) gets the e2e suite's quiet window, 180_000. Default: the spec's tailMs. */
  tailMs?: number;
  /** Episodes of this run, if not EPISODES: more of a rare run, for its pair questions. */
  episodes?: number;
}

export interface UiSpec {
  id: string;
  /** Page in app/e2e/demos/. */
  demo: string;
  /** Ground-truth use cases on this demo (dataset/groundTruth.ts), for reference. */
  useCases?: string[];
  runs: Run[];
  /** How long the job runs once started, ms: [min, max], one draw per episode. */
  durationMs?: [number, number];
  /** How long to keep watching after demo.trigger(), ms (default 15 s: a notify agent stops at its alert). */
  tailMs?: number;
  /** How long the page holds (job in progress) before demo.start(), ms. */
  holdMs?: number;
  /** Dials whose content can outgrow the crop chosen around them (a traceback printing under the
   *  output). The crop keeps watching the same region and those questions are asked even though the
   *  dial no longer fits; their answers must then rest on items seen inside the crop. */
  growing?: string[];
  states: string[];
  /** Runs in the page (serialized: no closures over Node values). `__ds` helpers are in scope. */
  read: () => Reading;
  /** name → CSS selector; the dial's box is the union of every element it matches. Prefix with
   *  "text:" to use the extent of what's rendered inside instead (a block that stretches across the
   *  row but holds one line of text). */
  dials: Record<string, string>;
  questions: QuestionSpec[];
  /** Two-screenshot questions (see PairSpec). The sweep then also captures a partner one loop
   *  before each boosted screenshot, so the rare pairs that straddle a change are there. */
  pairs?: PairSpec[];
}

export const defineUi = (spec: UiSpec): UiSpec => spec;

// Answer helpers, so tables stay short and readable.

/** noul from a set of yes states and a set of no states; any other state: skip. */
export const yesNo = (yes: string[], no: string[]) => (f: Frame): Label =>
  yes.includes(f.state) ? 'yes' : no.includes(f.state) ? 'no' : null;

/** choice from a state → label table; states not in it: skip. */
export const table = (t: Record<string, string>) => (f: Frame): Label => t[f.state] ?? null;

/** noul from whether an item is in the crop. */
export const seesItem = (item: string) => (f: Frame): Label => {
  const s = f.sees(item);
  return s === null ? null : s ? 'yes' : 'no';
};

/** score from a number: level i when bins[i-1] <= v < bins[i]. */
export const binned = (value: string, bins: number[]) => (f: Frame): Label => {
  const v = f.values[value];
  if (typeof v !== 'number' || Number.isNaN(v)) return null;
  let level = 0;
  while (level < bins.length && v >= bins[level]) level++;
  return level;
};

/** Pair answer: whether a value differs between the two screenshots ("yes" if it does), or null
 *  when either doesn't show it. `same` flips it ("Is the percentage the same in both?"). */
export const changed = (value: string, opts: { same?: boolean } = {}) => (now: Frame, before: Frame): Label => {
  const a = now.values?.[value], b = before.values?.[value];
  if (a === null || a === undefined || b === null || b === undefined) return null;
  return (JSON.stringify(a) !== JSON.stringify(b)) !== !!opts.same ? 'yes' : 'no';
};
