// Unreal's Movie Render Queue preview window ("Pipeline State: Producing Frames", three camera cuts).
// The window closes when the render is over. success: closes at the end; fail: closes early with a
// Message Log of errors. next_cut: the first cut finishes and the second starts (still going).

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'unreal_render',
  demo: 'unreal_render.html',
  useCases: ['unreal_render_stops', 'unreal_next_cut'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'next_cut', tailMs: 180_000 }],
  states: ['rendering', 'done', 'failed'],
  read: () => {
    const open = __ds.$('#pv')?.classList.contains('on');
    const log = __ds.$('#ml')?.classList.contains('on');
    const pct = __ds.text('#tf').match(/\((\d+)%\)/);
    const cut = __ds.text('#cn').match(/\((\d) of 3\)/);
    return {
      state: open ? 'rendering' : log ? 'failed' : 'done',
      values: { progress: open && pct ? Number(pct[1]) : null, cut: open && cut ? Number(cut[1]) : null },
      items: { log: log ? __ds.box('#ml') : null },
    };
  },
  dials: {
    pipeline: '#pv .inf[style*="left"] > div:last-child',
    overall: '#pv .inf[style*="left"]',
    cut: '#pv .inf[style*="right"]',
    title: '#pv .tb .u, #pv #tb',
    // The Message Log window, only on a failed render: a crop around where it opens.
    log: '#ml.on',
  },
  questions: [
    {
      id: 'e2e_pipeline_state', dial: 'pipeline', e2e: 'unreal_next_cut next_cut',
      q: { type: 'noul', instructions: "Does it say 'Producing Frames' as the Pipeline State?" },
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'e2e_producing_frames', dial: 'overall', e2e: 'unreal_render_stops fail',
      q: { type: 'noul', instructions: "Does it say 'Producing Frames' with frames or time remaining?" },
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'window_open', dial: 'title',
      q: { type: 'noul', instructions: 'Is the "Movie Pipeline Render (Preview)" window still open on screen?' },
      paraphrases: ['Is the Unreal render still going?', 'Is the Unreal render still in progress on screen, with the "Movie Pipeline Render (Preview)" window open?'],
      answer: yesNo(['rendering'], ['done', 'failed']),
    },
    {
      id: 'message_log', dial: 'log',
      q: { type: 'noul', instructions: 'Is there a Message Log window with errors on screen?' },
      answer: seesItem('log'),
    },
    {
      id: 'last_cut', dial: 'cut',
      q: { type: 'noul', instructions: 'Is it rendering the last camera cut, "SH0030 (3 of 3)"?' },
      answer: f => f.values.cut === null ? null : f.values.cut === 3 ? 'yes' : 'no',
    },
  ],
});
