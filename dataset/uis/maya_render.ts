// Arnold RenderView in Maya. The status bar says "rendering | 00:31:09 | 1920x1080 | ..." with a
// blue progress bar and a percentage beside it, then the render time and no bar however it ended.
// next_pass: the bar starts over for the next sampling pass, still "rendering".

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'maya_render',
  demo: 'maya_render.html',
  useCases: ['maya_render_stops', 'maya_next_pass'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'next_pass', tailMs: 180_000 }],
  states: ['rendering', 'stopped'],
  read: () => {
    const on = /^rendering \|/.test(__ds.text('#line'));
    return {
      state: on ? 'rendering' : 'stopped',
      values: { progress: on ? parseInt(__ds.text('#pct'), 10) : null },
    };
  },
  dials: {
    line: 'text:#line',
    bar: '#pb',
  },
  questions: [
    {
      id: 'e2e_rendering_samples', dial: 'line', e2e: 'maya_next_pass next_pass',
      q: { type: 'noul', instructions: "Does the status bar say 'rendering' with elapsed time and samples, showing the Arnold render is still in progress?" },
      answer: yesNo(['rendering'], ['stopped']),
    },
    {
      id: 'e2e_rendering', dial: 'line', e2e: 'maya_render_stops fail',
      q: { type: 'noul', instructions: "Does the status bar say 'rendering' showing the render is still in progress?" },
      answer: yesNo(['rendering'], ['stopped']),
    },
    {
      id: 'e2e_below_100', dial: 'bar', e2e: 'maya_render_stops success',
      q: { type: 'noul', instructions: 'Is there a rendering progress percentage below 100% on screen?' },
      answer: f => f.state === 'rendering' ? ((f.values.progress as number) < 100 ? 'yes' : 'no') : 'no',
    },
    {
      id: 'bar_showing', dial: 'bar',
      q: { type: 'noul', instructions: 'Is the blue progress bar still showing in the status bar on screen?' },
      paraphrases: ['Is the Arnold render still going?', 'Is the Arnold render still in progress on screen, with the blue bar in the status bar?'],
      answer: yesNo(['rendering'], ['stopped']),
    },
    {
      id: 'progress', dial: 'bar',
      q: { type: 'score', instructions: 'How far along is the render, by the percentage next to the progress bar?', criteria: ['under 25%', '25% to 50%', '50% to 75%', '75% or more'] },
      answer: binned('progress', [25, 50, 75]),
    },
  ],
  pairs: [
    {
      id: 'pair_progress_same', dial: 'bar',
      q: { type: 'noul', instructions: 'Is the render percentage the same in both images?' },
      answer: changed('progress', { same: true }),
    },
  ],
});
