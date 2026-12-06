// A video editor encoding Observer_AI_Promo_v1.mp4: a frame preview, the time remaining in big type,
// a bar and "Frame: 5184 of 17280". success: "Render Complete" / "…exported successfully."; fail: the
// window shakes, "Render Failed" / "Unable to produce frame. (Error code: -1609629695)" and Retry.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'fake_render',
  demo: 'fake_render.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['rendering', 'complete', 'failed'],
  read: () => ({
    state: !__ds.$('#success-area')?.classList.contains('hidden') ? 'complete'
      : !__ds.$('#failure-area')?.classList.contains('hidden') ? 'failed' : 'rendering',
    items: {
      end: __ds.box('#success-area:not(.hidden) h2, #failure-area:not(.hidden) h2'),
      time: __ds.box('#time-display'),
    },
  }),
  // The end card shows up under the progress layout, which stays on screen (its id's display:flex
  // beats .hidden): the frozen countdown alone doesn't say whether it ended, the end card does. The
  // card gets its own dial; before it shows, the crop around where it will be answers by state.
  dials: {
    progress: '#render-progress-layout',
    end: '#success-area:not(.hidden), #failure-area:not(.hidden)',
  },
  questions: [
    {
      id: 'rendering', dial: 'progress',
      q: { type: 'noul', instructions: 'Is the video still rendering, with a frame count and time remaining?' },
      paraphrases: ['Is there a render still in progress on screen, with time remaining and a frame count?', 'Is the video still being encoded on screen ("Encoding: Observer_AI_Promo_v1.mp4")?'],
      answer: f => f.state === 'rendering' ? 'yes' : f.sees('end') ? 'no' : null,
    },
    {
      id: 'complete', dial: 'end',
      q: { type: 'noul', instructions: 'Does it say "Render Complete" on screen?' },
      answer: yesNo(['complete'], ['rendering', 'failed']),
    },
    {
      id: 'failed', dial: 'end',
      q: { type: 'noul', instructions: 'Does it say "Render Failed"?' },
      answer: yesNo(['failed'], ['rendering', 'complete']),
    },
    {
      id: 'render_state', dial: 'end',
      q: {
        type: 'choice', instructions: 'What does the video editor show?',
        criteria: { rendering: 'still encoding', complete: 'Render Complete', failed: 'Render Failed' },
      },
      answer: f => f.state !== 'rendering' ? f.state : f.sees('time') ? 'rendering' : null,
    },
  ],
});
