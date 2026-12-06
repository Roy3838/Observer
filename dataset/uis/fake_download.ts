// A download window for system_update_package_v3.iso: "Downloading...", a bar, "100.4 MB / 250.0 MB"
// and an ETA. success: a green check, "Download Complete" / "250.0 MB saved to Downloads."; fail: the
// window shakes, "Download Failed" / "Network connection was lost." and Retry.

import { binned, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'fake_download',
  demo: 'fake_download.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['downloading', 'complete', 'failed'],
  read: () => {
    const mb = __ds.text('#progress-details').match(/^([\d.]+) MB \/ 250\.0 MB/);
    return {
      state: !__ds.$('#success-area')?.classList.contains('hidden') ? 'complete'
        : !__ds.$('#failure-area')?.classList.contains('hidden') ? 'failed' : 'downloading',
      values: { progress: mb ? Number(mb[1]) / 2.5 : null },
    };
  },
  // The end card replaces the progress area and is taller: it gets its own dial, and before it shows
  // the crop around where it will be answers by state.
  dials: {
    progress: '#progress-area',
    end: '#success-area:not(.hidden), #failure-area:not(.hidden)',
  },
  questions: [
    {
      id: 'downloading', dial: 'progress',
      q: { type: 'noul', instructions: 'Does it still say "Downloading..."?' },
      paraphrases: ['Is "Downloading..." still showing on screen?', 'Is the download still in progress on screen, with MB downloaded and an ETA?'],
      answer: yesNo(['downloading'], ['complete', 'failed']),
    },
    {
      id: 'complete', dial: 'end',
      q: { type: 'noul', instructions: 'Does it say "Download Complete" on screen?' },
      answer: yesNo(['complete'], ['downloading', 'failed']),
    },
    {
      id: 'failed', dial: 'end',
      q: { type: 'noul', instructions: 'Does it say "Download Failed"?' },
      answer: yesNo(['failed'], ['downloading', 'complete']),
    },
    {
      id: 'progress', dial: 'progress',
      q: { type: 'score', instructions: 'How much of the 250 MB has downloaded?', criteria: ['under 25%', '25–50%', '50–75%', 'over 75%'] },
      answer: f => f.state === 'downloading' ? binned('progress', [25, 50, 75])(f) : null,
    },
  ],
});
