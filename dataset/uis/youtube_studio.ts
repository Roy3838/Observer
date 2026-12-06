// YouTube Studio's Channel content with an upload in progress: the upload panel (bottom right) says
// "Uploading video…" / "38% uploaded · 12 minutes left" with a ring, and the draft row in the list says
// "38% uploaded". success: "Upload complete" / "Checks complete. No issues found."; fail: it slows near
// 93%, then "Upload failed" / "Network error. Try again." (red).

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'youtube_studio',
  demo: 'youtube_studio.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['uploading', 'complete', 'failed'],
  read: () => {
    const title = __ds.text('#mini-title');
    const pct = __ds.text('#mini-status').match(/^(\d+)% uploaded/);
    return {
      state: /Upload complete/.test(title) ? 'complete' : /Upload failed/.test(title) ? 'failed' : pct ? 'uploading' : null,
      values: { progress: pct ? Number(pct[1]) : null },
    };
  },
  dials: {
    mini: '#mini',
    draft: '#draft',
  },
  questions: [
    {
      id: 'uploading', dial: 'mini',
      q: { type: 'noul', instructions: 'Is the video still uploading, with a percentage uploaded showing?' },
      paraphrases: ['Is there an upload still in progress on screen ("Uploading…" with a percentage)?', 'Is the upload panel on screen still showing an upload percentage?'],
      answer: yesNo(['uploading'], ['complete', 'failed']),
    },
    {
      id: 'complete', dial: 'mini',
      q: { type: 'noul', instructions: 'Does the upload panel say "Upload complete"?' },
      answer: yesNo(['complete'], ['uploading', 'failed']),
    },
    {
      id: 'failed', dial: 'draft',
      q: { type: 'noul', instructions: 'Does it say "Upload failed" on screen?' },
      answer: yesNo(['failed'], ['uploading', 'complete']),
    },
    {
      id: 'upload_state', dial: 'mini',
      q: {
        type: 'choice', instructions: 'What does the YouTube upload panel show?',
        criteria: { uploading: 'still uploading', complete: 'upload complete', failed: 'upload failed' },
      },
      answer: f => f.state,
    },
    {
      id: 'progress', dial: 'mini',
      q: { type: 'score', instructions: 'How far along is the upload?', criteria: ['under 25%', '25–50%', '50–75%', 'over 75%'] },
      answer: f => f.state === 'uploading' ? binned('progress', [25, 50, 75])(f) : null,
    },
  ],
  // The failing upload crawls near 93% before it fails: frames a loop apart often show the same number.
  pairs: [
    {
      id: 'pair_pct_same', dial: 'mini',
      q: { type: 'noul', instructions: 'Is the upload percentage the same in both images?' },
      answer: changed('progress', { same: true }),
    },
  ],
});
