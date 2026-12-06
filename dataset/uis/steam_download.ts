// Steam's Downloads page for Cyberpunk 2077: "Downloading 47%" with time remaining, then
// "Installing N%" (downloaded isn't ready to play). success: the game moves to Completed with
// "Ready to play" and a PLAY button, and the footer says "Download complete"; fail: "DISK WRITE
// ERROR" and the footer says "Paused". Balatro is already "Ready to play" in Completed: not it.

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'steam_download',
  demo: 'steam_download.html',
  useCases: ['steam_ready'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['downloading', 'installing', 'ready', 'error'],
  read: () => {
    const st = __ds.text('#st'), foot = __ds.text('#footst');
    const pct = st.match(/(\d+)%/);
    return {
      state: /DISK WRITE ERROR/.test(st) ? 'error' : /^Downloading/.test(st) ? 'downloading' : /^Installing/.test(st) ? 'installing'
        : foot === 'Download complete' ? 'ready' : null,
      values: { progress: /^Downloading/.test(st) && pct ? Number(pct[1]) : null },
    };
  },
  dials: {
    status: '#current .status',
    footer: '.foot > .ms, #footst',  // the DOWNLOADS label and status at the bar's left
  },
  questions: [
    {
      id: 'e2e_download_below_100', dial: 'status', e2e: 'steam_ready fail',
      q: { type: 'noul', instructions: 'Is there a download percentage below 100% on screen?' },
      // "Installing 45%" is a percentage below 100% but not a download one: can't say.
      answer: f => f.state === 'installing' ? null : f.state === 'downloading' ? 'yes' : 'no',
    },
    {
      id: 'downloading', dial: 'status',
      q: { type: 'noul', instructions: 'Does it say "Downloading" with a percentage?' },
      paraphrases: ['Is Steam still "Downloading" on screen, with a percentage?'],
      answer: yesNo(['downloading'], ['installing', 'ready', 'error']),
    },
    {
      id: 'installing', dial: 'status',
      q: { type: 'noul', instructions: 'Does the status say "Installing"?' },
      answer: yesNo(['installing'], ['downloading', 'ready', 'error']),
    },
    {
      id: 'disk_error', dial: 'status',
      q: { type: 'noul', instructions: 'Is there a "DISK WRITE ERROR" on screen?' },
      answer: yesNo(['error'], ['downloading', 'installing', 'ready']),
    },
    {
      id: 'footer_complete', dial: 'footer',
      q: { type: 'noul', instructions: 'Does the bottom bar say "Download complete"?' },
      paraphrases: ['Does the DOWNLOADS bar at the bottom say "Download complete"?'],
      answer: yesNo(['ready'], ['downloading', 'installing', 'error']),
    },
    {
      id: 'progress', dial: 'status',
      q: { type: 'score', instructions: 'How far along is the download, by its percentage?', criteria: ['under 50%', '50% to 75%', '75% to 90%', '90% or more'] },
      answer: binned('progress', [50, 75, 90]),
    },
  ],
  pairs: [
    {
      id: 'pair_download_moved', dial: 'status',
      q: { type: 'noul', instructions: 'Has the download percentage gone up between these two screenshots?' },
      answer: changed('progress'),
    },
  ],
});
