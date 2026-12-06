// After Effects' Render Queue with six comps. The dial is the Current Render header: a progress bar,
// a percentage and "❚❚ Pause" / "Stop" at its right while the queue runs; "Render" / "Queue in
// AME" (greyed) once it's over. success: all six Done. fail: comp 4 fails partway and 5 and 6 fail
// right after ("Failed at 0;00;24;14"). next_comp: comp 2 finishes and comp 3 starts (still going).

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'aftereffects_queue',
  demo: 'aftereffects_queue.html',
  useCases: ['ae_queue_finishes', 'ae_next_comp'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'next_comp', tailMs: 180_000 }],
  states: ['rendering', 'done', 'failed'],
  read: () => {
    const statuses = __ds.$$('#list .it').map(r => __ds.text(r.children[5]));
    const idle = __ds.$('#cur')?.classList.contains('idle');
    const failed = statuses.filter(s => s.startsWith('Failed')).length;
    const pct = Number(__ds.text('#cur .n').replace('%', ''));
    return {
      state: !idle ? 'rendering' : failed ? 'failed' : 'done',
      values: {
        progress: idle ? null : pct,
        done: statuses.filter(s => s === 'Done').length,
        failed,
      },
    };
  },
  dials: {
    header: 'text:#cur',
    buttons: '#cur .btns',
    list: '#list .it > b, #list .it > span:nth-child(6)',  // the Comp Name and Status columns
  },
  questions: [
    {
      id: 'e2e_progress_or_rendering', dial: 'header', e2e: 'ae_next_comp next_comp',
      q: { type: 'noul', instructions: 'Is there a render progress percentage or "Rendering" status text showing a render still in progress?' },
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'e2e_render_in_progress', dial: 'header', e2e: 'ae_queue_finishes fail',
      q: { type: 'noul', instructions: 'Is there a render in progress showing rendering status, a percentage, or "Rendering" with items remaining?' },
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'e2e_below_100', dial: 'header', e2e: 'ae_queue_finishes success',
      q: { type: 'noul', instructions: 'Is there a render in progress showing a percentage below 100% or frames rendering on screen?' },
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'pause_stop', dial: 'buttons',
      q: { type: 'noul', instructions: 'Are the "Pause" and "Stop" buttons showing at the top right of the Render Queue?' },
      paraphrases: ['Is the After Effects queue still rendering?', 'Is the Render Queue still rendering, with "Pause" and "Stop" buttons on screen?'],
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'any_failed', dial: 'list',
      q: { type: 'noul', instructions: 'Does any comp in the Render Queue say "Failed"?' },
      answer: f => (f.values.failed as number) > 0 ? 'yes' : 'no',
    },
    {
      id: 'queue_status', dial: 'list',
      q: {
        type: 'choice', instructions: 'What is the Render Queue status?',
        criteria: { rendering: 'a comp is still Rendering', done: 'every comp is Done', failed: 'one or more comps Failed and nothing is rendering' },
      },
      answer: f => f.state === 'rendering' ? ((f.values.failed as number) > 0 ? null : 'rendering') : f.state,
    },
    {
      id: 'progress', dial: 'header',
      q: { type: 'score', instructions: 'How far along is the current render, by its percentage?', criteria: ['under 25%', '25% to 50%', '50% to 75%', '75% or more'] },
      answer: binned('progress', [25, 50, 75]),
    },
  ],
  pairs: [
    {
      id: 'pair_progress_moved', dial: 'header',
      q: { type: 'noul', instructions: 'Has the Current Render percentage changed between these two images?' },
      answer: changed('progress'),
    },
  ],
});
