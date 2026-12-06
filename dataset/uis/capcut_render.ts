// CapCut exporting a 4K video: the Export window shows the frame being encoded with a spinner and a
// percentage over it ("Exporting video…") and a bar under it. success: "Exported" with a check and
// Open folder / Share / Done; fail: "Export failed" (Error code: -2003) with Retry; stalled: it stops
// at 62% and looks like it's still exporting (the trigger is three minutes of no movement).

import { binned, changed, defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'capcut_render',
  demo: 'capcut_render.html',
  useCases: ['render_fails'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'stalled' }],
  states: ['exporting', 'exported', 'failed'],
  read: () => {
    const title = __ds.text('#title');
    const pct = __ds.$('#pct') ? parseInt(__ds.text('#pct'), 10) : null;
    return {
      state: title === 'Exporting' ? 'exporting' : title === 'Export complete' ? 'exported' : title === 'Export failed' ? 'failed' : null,
      values: { progress: pct },
      items: { retry: __ds.$$('#foot span').some(s => __ds.text(s) === 'Retry') ? __ds.box('#foot .p') : null },
    };
  },
  dials: {
    window: '.dlg:has(#title)',
    overlay: '#over',
    head: '.dlg:has(#title) > .h',
    foot: '#foot',
  },
  questions: [
    {
      id: 'e2e_export_status', dial: 'window', e2e: 'render_fails fail',
      q: {
        type: 'choice', instructions: 'What does the export status show?',
        criteria: {
          done: 'export finished, complete, done message',
          exporting: 'still exporting, with percentage or Exporting video text',
          failed: 'export failed, error, or was cancelled',
        },
      },
      answer: f => ({ exporting: 'exporting', exported: 'done', failed: 'failed' } as Record<string, string>)[f.state],
    },
    {
      id: 'pct_below_100', dial: 'overlay',
      q: { type: 'noul', instructions: 'Is there an export percentage below 100% on screen?' },
      paraphrases: ['Is CapCut still exporting the video?', 'Is the export still in progress on screen, with a percentage below 100%?'],
      answer: yesNo(['exporting'], ['exported', 'failed']),
    },
    {
      id: 'exported', dial: 'overlay',
      q: { type: 'noul', instructions: 'Does it say "Exported" with a check mark on screen?' },
      answer: yesNo(['exported'], ['exporting', 'failed']),
    },
    {
      id: 'export_failed', dial: 'head',
      q: { type: 'noul', instructions: 'Does the export window title say "Export failed"?' },
      answer: yesNo(['failed'], ['exporting', 'exported']),
    },
    {
      id: 'retry', dial: 'foot',
      q: { type: 'noul', instructions: 'Is there a Retry button on screen?' },
      answer: seesItem('retry'),
    },
    {
      id: 'progress', dial: 'overlay',
      q: { type: 'score', instructions: 'How far along is the export, by its percentage?', criteria: ['under 25%', '25% to 50%', '50% to 75%', '75% or more'] },
      answer: f => f.state === 'exporting' ? binned('progress', [25, 50, 75])(f) : null,
    },
  ],
  // A stall watcher's view: the export stuck at 62% (stalled) looks live on any one frame.
  pairs: [
    {
      id: 'pair_pct_same', dial: 'overlay',
      q: { type: 'noul', instructions: 'Is the export percentage the same in both images?' },
      answer: changed('progress', { same: true }),
    },
    {
      id: 'pair_changed', dial: 'overlay',
      q: { type: 'noul', instructions: 'Has the export moved on between these two screenshots, to a different percentage or a finished or failed export?' },
      paraphrases: ['Was there a significant change between these screenshots?'],
      answer: (now, before) => now.state !== before.state ? 'yes' : changed('progress')(now, before),
    },
  ],
});
