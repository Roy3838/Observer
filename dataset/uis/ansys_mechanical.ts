// Ansys Mechanical solving a static structural model. The status bar is the dial: "(31%) Solving
// the mathematical model..." beside a progress bar, then "Ready" however the solve went. The
// Outline's Solution row tells the endings apart: green lightning while solving, green check when
// solved, red lightning when it failed. blink: "Ready" for 6 s between meshing and solving, with
// the tree still showing the solve as running.

import { binned, defineUi, yesNo } from '../lib/spec.ts';

const RUNNING = ['solving', 'preparing'];

export default defineUi({
  id: 'ansys_mechanical',
  demo: 'ansys_mechanical.html',
  useCases: ['ansys_solve_stops', 'ansys_blink'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'blink', tailMs: 180_000 }],
  states: ['solving', 'preparing', 'ready'],
  read: () => {
    const status = __ds.text('#left');
    const pct = status.match(/\((\d+)%\)/);
    const solution = __ds.$$('#tree > div').find(d => __ds.text(d).includes('Solution (A6)'));
    const icon = solution?.querySelector('.s');
    const tree = icon?.classList.contains('bad') ? 'failed' : icon?.classList.contains('ok') ? 'done' : icon?.classList.contains('run') ? 'running' : null;
    const detailRow = __ds.$$('#det tr').find(r => __ds.text(r.querySelector('td')) === 'Status');
    const details = __ds.text(detailRow?.querySelector('.v'));
    return {
      state: /Solving the mathematical model/.test(status) ? 'solving'
        : /Building mathematical model|Overall Progress/.test(status) ? 'preparing'
        : status === 'Ready' ? 'ready' : null,
      values: { progress: pct ? Number(pct[1]) : null, tree, details },
    };
  },
  dials: {
    status: '#left',
    tree: '#tree',
    details: '#det',
  },
  questions: [
    // The MCP's own questions in the e2e suite, word for word.
    {
      id: 'e2e_solving_word', dial: 'status', e2e: 'ansys_solve_stops fail',
      q: { type: 'noul', instructions: 'Is the word Solving visible on screen?' },
      answer: yesNo(['solving'], ['preparing', 'ready']),
    },
    {
      id: 'e2e_solve_progress', dial: 'status', e2e: 'ansys_solve_stops success',
      q: { type: 'noul', instructions: "Is there a solve progress percentage or 'Solving the mathematical model' in-progress text on screen?" },
      // "(10%) Building mathematical model..." shows a percentage too; "Overall Progress..." doesn't.
      answer: f => f.state === 'solving' || typeof f.values.progress === 'number' ? 'yes' : 'no',
    },
    {
      id: 'e2e_overall_progress', dial: 'status', e2e: 'ansys_blink blink',
      q: { type: 'noul', instructions: 'Is the Overall Progress bar filled or actively showing that a solve is running?' },
      answer: yesNo(RUNNING, ['ready']),
    },
    {
      id: 'status_running', dial: 'status',
      q: { type: 'noul', instructions: 'Is there a progress bar in the status bar on screen, showing the solve is still running?' },
      paraphrases: ['Is the solve still running?', 'Is the status bar still showing progress instead of "Ready"?', 'Is the solve still in progress on screen, with the status bar not yet back to "Ready"?'],
      answer: yesNo(RUNNING, ['ready']),
    },
    {
      id: 'status_ready', dial: 'status',
      q: { type: 'noul', instructions: 'Does the status bar say "Ready"?' },
      answer: yesNo(['ready'], RUNNING),
    },
    {
      id: 'progress', dial: 'status',
      q: { type: 'score', instructions: 'How far along is the solve, by the percentage in the status bar?', criteria: ['under 25%', '25% to 50%', '50% to 75%', '75% or more'] },
      answer: binned('progress', [25, 50, 75]),
    },
    {
      id: 'tree_solution', dial: 'tree',
      q: {
        type: 'choice', instructions: 'What is the solve status in the Outline tree?',
        criteria: {
          running: 'still solving: green lightning bolts next to Solution (A6)',
          done: 'solved: green check marks next to Solution (A6) and its results',
          failed: 'failed: red lightning bolts next to Solution (A6)',
        },
      },
      answer: f => (f.values.tree as string) ?? null,
    },
    {
      id: 'tree_failed', dial: 'tree',
      q: { type: 'noul', instructions: 'Is there a red lightning bolt next to "Solution (A6)" on screen?' },
      paraphrases: ['Did the solve fail? Look for red lightning bolts in the Outline tree.'],
      answer: f => f.values.tree === 'failed' ? 'yes' : f.values.tree ? 'no' : null,
    },
    {
      id: 'details_failed', dial: 'details',
      q: { type: 'noul', instructions: 'Does the Status row in Details say "Solve Failed"?' },
      answer: f => f.values.details === 'Solve Failed' ? 'yes' : f.values.details ? 'no' : null,
    },
    {
      id: 'details_required', dial: 'details',
      q: { type: 'noul', instructions: 'Does the Status in the Details panel still say "Solve Required"?' },
      answer: f => f.values.details === 'Solve Required' ? 'yes' : f.values.details ? 'no' : null,
    },
  ],
});
