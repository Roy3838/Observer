// Crops and answers: turns the sweep's screenshots (out/moments/<ui>.jsonl) into samples.
//
//   pnpm label                      every UI with moments
//   pnpm label ansys_mechanical
//   CROPS=3 pnpm label              crops per dial per screenshot
//
// Like an Observer agent, a crop is chosen once per episode, while the job is still going (from the
// dial's box on the episode's first screenshot), and kept for every screenshot after: CROPS crops
// per one-line dial per episode (one for a taller dial), each one standing for an agent the MCP could
// have built. Margins come from
// one of three bands fitted to the crops the MCP picks in the e2e suite (mostly thin strips around
// the dial's text; see compare.py). On every screenshot, a crop is asked each question whose dial
// it fully contained when it was chosen (and still does, if the dial is still there; a dial that
// vanished, like a closed window, is part of what the crop shows); the answer comes from the spec, given the screenshot's
// reading and which items the crop shows. Crops are boxes: build.py cuts the pixels.
//
// Writes out/samples/<ui>.jsonl, one line per crop:
//   { id, ui, moments, images, crop_id, crop: {x,y,w,h} (CSS px), dpr, band, jpeg, phase, sampling,
//     state, values, qa: [{ qid, question, answer, wording }] }
// `images` is one screenshot, or for a pair row (spec.pairs) two: [now, one loop before], the order
// System One gets $SCREEN and $IMEMORY in; a pair row also has `before: { state, values, phase }`.

import fs from 'node:fs';
import path from 'node:path';
import { LOOP_MS, rng, seedOf } from './page.ts';
import type { Box, Frame, Label, PairSpec, Question, QuestionSpec, UiSpec } from './spec.ts';
import { UIS } from '../uis/index.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const OUT = path.join(ROOT, 'out');
const CROPS = Number(process.env.CROPS ?? 3);
// The MCP mostly crops one line of text (a status bar, a badge); a taller region (a list, a tree)
// is rarer. Dials taller than this get one crop per episode instead of CROPS (fitted to e2e).
const LINE_MAX_H = 60;
const JPEG_SHARE = 0.3; // desktop path: raw frames are JPEG before the crop (streamManager.ts)
const MIN_W = 48, MIN_H = 20;

type Band = 'tight' | 'medium' | 'wide';

const inside = (b: Box, c: Box, tol = 0.5) =>
  b.x >= c.x - tol && b.y >= c.y - tol && b.x + b.w <= c.x + c.w + tol && b.y + b.h <= c.y + c.h + tol;
const overlaps = (b: Box, c: Box) => b.x < c.x + c.w && c.x < b.x + b.w && b.y < c.y + c.h && c.y < b.y + b.h;

/** A crop of the viewport (W×H) that contains the whole dial d. */
export function sampleCrop(d: Box, W: number, H: number, r: () => number): { crop: Box; band: Band } {
  const u = r();
  const band: Band = u < 0.7 ? 'tight' : u < 0.95 ? 'medium' : 'wide';
  // Margins (CSS px, both sides together) per band, fitted to the e2e suite's crops.
  const size = (dw: number, V: number, min: number, axis: 'x' | 'y') => {
    let s: number;
    if (band === 'tight') s = dw + r() * (axis === 'x' ? 80 : 24);
    else if (band === 'medium') s = dw + (axis === 'x' ? 20 + r() * 380 : 10 + r() * 150);
    else s = Math.max(dw, (0.5 + 0.5 * r()) * V);
    return Math.min(V, Math.max(s, min, dw));
  };
  const cw = size(d.w, W, MIN_W, 'x'), ch = size(d.h, H, MIN_H, 'y');
  const place = (start: number, dw: number, cs: number, V: number) => {
    const x = start - r() * (cs - dw);
    return Math.min(Math.max(0, x), V - cs);
  };
  const x = place(d.x, d.w, cw, W), y = place(d.y, d.h, ch, H);
  return { crop: { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, w: Math.round(cw * 10) / 10, h: Math.round(ch * 10) / 10 }, band };
}

function check(ui: string, qs: QuestionSpec | PairSpec, label: Label) {
  const q = qs.q;
  const ok = q.type === 'noul' ? label === 'yes' || label === 'no'
    : q.type === 'choice' ? typeof label === 'string' && label in q.criteria
    : Number.isInteger(label) && (label as number) >= 0 && (label as number) < q.criteria.length;
  if (!ok) throw new Error(`${ui}/${qs.id}: answer ${JSON.stringify(label)} isn't a ${q.type} answer`);
}

function labelUi(spec: UiSpec) {
  const file = path.join(OUT, 'moments', `${spec.id}.jsonl`);
  if (!fs.existsSync(file)) { console.log(`  ${spec.id}: no moments (run the sweep first)`); return; }
  const moments = fs.readFileSync(file, 'utf8').trim().split('\n').filter(Boolean).map(l => JSON.parse(l));
  const byDial = new Map<string, QuestionSpec[]>(), pairsByDial = new Map<string, PairSpec[]>();
  for (const qs of spec.questions) byDial.set(qs.dial, [...(byDial.get(qs.dial) ?? []), qs]);
  for (const ps of spec.pairs ?? []) pairsByDial.set(ps.dial, [...(pairsByDial.get(ps.dial) ?? []), ps]);
  const dials = [...new Set([...byDial.keys(), ...pairsByDial.keys()])];

  // Each episode's crops, from its first screenshot that shows the dial.
  // `base`: every dial's box when the crop was chosen, the region the agent watches from then on.
  const outgrew = new Map<string, number>();
  const crops = new Map<string, { crop: Box; band: Band; base: Record<string, Box | null> }>();
  for (const m of [...moments].sort((a, b) => a.t - b.t)) {
    for (const dial of dials) {
      const d: Box | null = m.dials[dial];
      if (!d) continue;
      const n = d.h <= LINE_MAX_H ? CROPS : 1;
      if (crops.has(`${m.ui}/${m.episode.id}/${dial}/0`)) continue;
      for (let k = 0; k < n; k++) {
        const cid = `${m.ui}/${m.episode.id}/${dial}/${k}`;
        crops.set(cid, { ...sampleCrop(d, m.episode.viewport.w, m.episode.viewport.h, rng(seedOf(cid))), base: m.dials });
      }
    }
  }

  // The crop must have been made around the question's dial. If the dial is still on the page it
  // must still be in the crop; if it's gone (a window closed, a bar hid), the crop shows that it's
  // gone and the state answers.
  const fits = (dial: string, m: any, crop: Box, base: Record<string, Box | null>) => {
    const was: Box | null = base[dial], now: Box | null = m.dials[dial];
    if (!was || !inside(was, crop)) return false;
    if (now && !inside(now, crop) && !spec.growing?.includes(dial)) { outgrew.set(dial, (outgrew.get(dial) ?? 0) + 1); return false; }
    return true;
  };
  const frameOf = (m: any, crop: Box): Frame => ({
    state: m.state, values: m.values,
    sees: item => {
      const b: Box | null | undefined = m.items[item];
      if (!b || !overlaps(b, crop)) return false;
      return inside(b, crop) ? true : null;
    },
  });
  // One wording per crop for the whole episode, like an agent's fixed prompt.
  const worded = (cid: string, qs: QuestionSpec | PairSpec, answer: Label) => {
    const wordings = [qs.q.instructions as string, ...(qs.paraphrases ?? [])];
    const wording = Math.floor(rng(seedOf(cid, qs.id))() * wordings.length);
    return { qid: qs.id, question: { ...qs.q, instructions: wordings[wording] } as Question, answer, wording };
  };
  // A pair's earlier screenshot: the one an agent saved to $IMEMORY a loop before (same episode).
  const at = new Map(moments.map(m => [`${m.episode.id}/${m.t}`, m]));

  const lines: string[] = [];
  let empty = 0, pairRows = 0;
  for (const m of moments) {
    for (const dial of dials) {
      for (let k = 0; k < CROPS; k++) {
        const cid = `${m.ui}/${m.episode.id}/${dial}/${k}`;
        if (!crops.has(cid)) continue;
        const { crop, band, base } = crops.get(cid)!;
        const rj = rng(seedOf(cid, 'jpeg'));
        const jpeg = rj() < JPEG_SHARE ? 70 + Math.floor(rj() * 26) : null;
        const row = { ui: spec.id, crop_id: cid, crop, dpr: m.episode.dpr, band, jpeg, phase: m.phase, sampling: m.sampling, state: m.state, values: m.values };

        const qa = [];
        for (const qs of byDial.get(dial) ?? []) {
          if (!fits(dial, m, crop, base)) continue;
          const answer = qs.answer(frameOf(m, crop));
          if (answer === null) continue;
          check(spec.id, qs, answer);
          qa.push(worded(cid, qs, answer));
        }
        if (qa.length) lines.push(JSON.stringify({ id: `${m.id}/${dial}/${k}`, moments: [m.id], images: [m.image], ...row, qa }));
        else if (byDial.has(dial)) empty++;

        // One crop per pair (k 0): a pair is already two frames, and on a loop most moments have one.
        const prev = k === 0 ? at.get(`${m.episode.id}/${m.t - LOOP_MS}`) : undefined;
        if (!prev) continue;
        const pqa = [];
        for (const ps of pairsByDial.get(dial) ?? []) {
          if (!fits(dial, m, crop, base) || !fits(dial, prev, crop, base)) continue;
          const answer = ps.answer(frameOf(m, crop), frameOf(prev, crop));
          if (answer === null) continue;
          check(spec.id, ps, answer);
          pqa.push(worded(cid, ps, answer));
        }
        if (pqa.length) {
          pairRows++;
          lines.push(JSON.stringify({
            id: `${m.id}/${dial}/${k}/pair`, moments: [m.id, prev.id], images: [m.image, prev.image], ...row,
            before: { state: prev.state, values: prev.values, phase: prev.phase }, qa: pqa,
          }));
        }
      }
    }
  }
  fs.mkdirSync(path.join(OUT, 'samples'), { recursive: true });
  // Only when it changed: build.py re-cuts a UI's frames when its samples file is newer than them.
  const target = path.join(OUT, 'samples', `${spec.id}.jsonl`), body = lines.join('\n') + '\n';
  if (!fs.existsSync(target) || fs.readFileSync(target, 'utf8') !== body) fs.writeFileSync(target, body);
  console.log(`  ${spec.id}: ${moments.length} screenshots → ${lines.length - pairRows} crops (${empty} with no answerable question)${pairRows ? ` + ${pairRows} pairs` : ''}`);
  // A dial that moves or widens after its crop was chosen loses those questions: worth a look.
  if (outgrew.size) console.log(`    dial left its crop (questions skipped): ${[...outgrew].map(([d, n]) => `${d} ${n}`).join(', ')}`);
}

const wanted = process.argv.slice(2);
for (const spec of wanted.length ? UIS.filter(s => wanted.includes(s.id)) : UIS) labelUi(spec);
