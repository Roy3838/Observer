// A Next.js dev server (`pnpm dev`) in a Terminal, logging requests (" GET /api/cart 200 in 42ms").
// Over the run five different errors print in red (" ⨯ Error: connect ECONNREFUSED…", a TypeError, a
// Stripe 429, an ENOENT, a JSON SyntaxError), plus two yellow ⚠ lines that aren't errors. Each error
// scrolls off the top after ~40 lines. The E2E task logs each error once: pairs ask what's new.
// The log is bottom-anchored and clips its top, so a line counts only if it's inside the pane.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'terminal_errors',
  demo: 'terminal_errors.html',
  useCases: ['terminal_errors'],
  runs: [{ outcome: 'success' }],
  states: ['clean', 'error'],
  read: () => {
    const pane = __ds.box('#log');
    const KINDS: [RegExp, string][] = [[/ECONNREFUSED/, 'database'], [/customerId/, 'undefined'], [/status 429/, 'rate_limit'], [/ENOENT/, 'missing_file'], [/not valid JSON/, 'json']];
    // A line counts only if the pane shows all of it; a half-hidden error at the top makes the
    // answers unknowable.
    const seen = (d: Element) => {
      const b = __ds.box(d);
      if (!b || !pane || b.y + b.h <= pane.y || b.y >= pane.y + pane.h) return 'none';
      return b.y >= pane.y - 1 && b.y + b.h <= pane.y + pane.h + 1 ? 'all' : 'part';
    };
    const lines = __ds.$$('#log > div').map(d => ({ d, seen: seen(d) }));
    const shown = lines.filter(l => l.seen === 'all').map(l => l.d);
    const cutErr = lines.some(l => l.seen === 'part' && /⨯/.test(__ds.text(l.d)));
    const errs = shown.filter(d => /⨯/.test(__ds.text(d)));
    const last = errs[errs.length - 1];
    return {
      state: errs.length ? 'error' : cutErr ? null : 'clean',
      values: {
        newest: last ? KINDS.find(([re]) => re.test(__ds.text(last)))?.[1] ?? null : 'none',
      },
      items: { err: last ? __ds.box(last) : null },
    };
  },
  dials: {
    log: '#log',
    tail: '#log > div:nth-last-child(-n+10)',
  },
  // Long lines wrap, so the last ten lines change height.
  growing: ['tail'],
  questions: [
    {
      id: 'error_on_screen', dial: 'log',
      q: { type: 'noul', instructions: 'Is there an error (a red ⨯ line) in the terminal on screen?' },
      paraphrases: ['Does the dev server log show an error?'],
      answer: f => f.state === 'error' ? seesItem('err')(f) : 'no',
    },
    {
      id: 'only_requests', dial: 'log',
      q: { type: 'noul', instructions: 'Are there only normal requests and compiles in the terminal, with no errors?' },
      paraphrases: ['Is the dev server still showing only normal requests on screen, with no red "⨯" errors?'],
      answer: yesNo(['clean'], ['error']),
    },
    {
      id: 'error_in_tail', dial: 'tail',
      q: { type: 'noul', instructions: 'Is there an error in the last lines of the terminal?' },
      answer: f => f.state === 'error' ? seesItem('err')(f) : 'no',
    },
    {
      id: 'newest_error', dial: 'log',
      q: {
        type: 'choice', instructions: 'What is the newest error in the terminal?',
        criteria: {
          none: 'no errors on screen', database: 'database connection refused (ECONNREFUSED 5432)', undefined: "reading 'customerId' of undefined",
          rate_limit: 'Stripe rate limit (429)', missing_file: 'missing file (ENOENT)', json: 'invalid JSON (SyntaxError)',
        },
      },
      answer: f => f.values.newest as string | null,
    },
  ],
  pairs: [
    {
      id: 'pair_new_error', dial: 'log',
      q: { type: 'noul', instructions: 'Is there a new error in the first image that was not in the second?' },
      answer: (now, before) => {
        const a = now.values.newest, b = before.values.newest;
        if (a === null || b === null) return null;
        return a !== 'none' && a !== b ? 'yes' : 'no';
      },
    },
  ],
});
