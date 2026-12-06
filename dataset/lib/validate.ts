// Checks a UI is ready to be in the dataset. Exits 1 on any error.
//
//   pnpm validate                    every UI
//   pnpm validate gmail_inbox
//
// Spec: states, dials and question ids are unique and referenced right; choice/score questions are
// well formed. After a sweep (out/logs): every episode triggered, every declared state was seen.
// After a build (out/frames): every question was asked and got at least two different answers.

import fs from 'node:fs';
import path from 'node:path';
import type { UiSpec } from './spec.ts';
import { UIS } from '../uis/index.ts';

const OUT = path.resolve(import.meta.dirname, '..', 'out');
const DEMOS = path.resolve(import.meta.dirname, '../../app/e2e/demos');

function validate(spec: UiSpec): { errors: string[]; warnings: string[] } {
  const errors: string[] = [], warnings: string[] = [];
  const dupes = (xs: string[]) => xs.filter((x, i) => xs.indexOf(x) !== i);

  if (!fs.existsSync(path.join(DEMOS, spec.demo))) errors.push(`demo ${spec.demo} isn't in app/e2e/demos`);
  if (dupes(spec.states).length) errors.push(`duplicate states: ${dupes(spec.states)}`);
  // Single-frame questions and pair questions: ids are unique across both.
  const asked = [...spec.questions, ...(spec.pairs ?? [])];
  if (dupes(asked.map(q => q.id)).length) errors.push(`duplicate question ids: ${dupes(asked.map(q => q.id))}`);
  for (const qs of asked) {
    if (!(qs.dial in spec.dials)) errors.push(`${qs.id}: dial "${qs.dial}" isn't in dials`);
    if (typeof qs.q.instructions !== 'string' || !qs.q.instructions.trim()) errors.push(`${qs.id}: needs instructions`);
    if (qs.q.type === 'choice' && Object.keys(qs.q.criteria).length < 2) errors.push(`${qs.id}: a choice needs 2+ criteria`);
    if (qs.q.type === 'score' && qs.q.criteria.length < 2) errors.push(`${qs.id}: a score needs 2+ levels`);
    for (const p of qs.paraphrases ?? []) if (!p.trim()) errors.push(`${qs.id}: empty paraphrase`);
  }

  const logFile = path.join(OUT, 'logs', `${spec.id}.sweep.json`);
  if (fs.existsSync(logFile)) {
    const log = JSON.parse(fs.readFileSync(logFile, 'utf8'));
    const seen = new Set<string>();
    for (const ep of log.episodes) {
      Object.keys(ep.states).forEach(s => seen.add(s));
      if (!ep.triggered) errors.push(`episode ${ep.id} never triggered`);
      if (ep.unknown) warnings.push(`episode ${ep.id}: ${ep.unknown}/${ep.ticks} ticks read no state`);
      const dropped = Object.values(ep.dropped as Record<string, number>).reduce((a, b) => a + b, 0);
      if (dropped) warnings.push(`episode ${ep.id}: ${dropped} screenshots dropped ${JSON.stringify(ep.dropped)}`);
    }
    const never = spec.states.filter(s => !seen.has(s));
    if (never.length) errors.push(`states never seen: ${never.join(', ')}`);
  } else errors.push('not swept yet');

  const framesFile = path.join(OUT, 'frames', `${spec.id}.jsonl`);
  if (fs.existsSync(framesFile)) {
    const answers = new Map<string, Set<string>>();
    for (const line of fs.readFileSync(framesFile, 'utf8').split('\n').filter(Boolean)) {
      for (const qa of JSON.parse(line).qa) {
        if (!answers.has(qa.qid)) answers.set(qa.qid, new Set());
        answers.get(qa.qid)!.add(JSON.stringify(qa.answer));
      }
    }
    for (const qs of asked) {
      const a = answers.get(qs.id);
      if (!a) errors.push(`${qs.id}: never asked (its dial never fully fit a crop, or it never had an answer)`);
      else if (a.size < 2) errors.push(`${qs.id}: always answered ${[...a][0]}`);
    }
  } else errors.push('not built yet');
  return { errors, warnings };
}

const wanted = process.argv.slice(2);
let failed = false;
for (const spec of wanted.length ? UIS.filter(s => wanted.includes(s.id)) : UIS) {
  const { errors, warnings } = validate(spec);
  console.log(`${errors.length ? '✗' : '✓'} ${spec.id}`);
  errors.forEach(e => console.log(`    error: ${e}`));
  warnings.forEach(w => console.log(`    warn:  ${w}`));
  failed ||= errors.length > 0;
}
process.exit(failed ? 1 : 0);
