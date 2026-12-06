// Ubuntu's Software Updater with Details open (apt's log): "Downloading updates…", a bar and
// "Downloading 23 of 61 · 1.9 MB/s" creeping. Then "Installing updates…" while apt unpacks and sets up
// packages, and it ends by outcome: success, "The computer needs to restart to finish installing
// updates." with Restart Now; fail, linux-image's post-install script fails: "Could not install the
// upgrades" (red icon).

import { binned, defineUi, table, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'linux_update',
  demo: 'linux_update.html',
  useCases: ['linux_done'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['downloading', 'installing', 'restart', 'failed'],
  read: () => {
    const done = document.body.classList.contains('done');
    const end = __ds.text('#end h2'), phase = __ds.text('#phase');
    const n = __ds.text('#sub').match(/Downloading (\d+) of 61/);
    return {
      state: done ? (/needs to restart/.test(end) ? 'restart' : /Could not install/.test(end) ? 'failed' : null)
        : /^Downloading/.test(phase) ? 'downloading' : /^Installing/.test(phase) ? 'installing' : null,
      values: { downloaded: !done && n ? Number(n[1]) : null },
    };
  },
  dials: {
    phase: '#upd .main',
    sub: '#sub',
  },
  questions: [
    {
      id: 'installing', dial: 'phase',
      q: { type: 'noul', instructions: 'Does it say "Installing updates…"?' },
      answer: yesNo(['installing'], ['downloading', 'restart', 'failed']),
    },
    {
      id: 'still_running', dial: 'phase',
      q: { type: 'noul', instructions: 'Is Software Updater still downloading or installing updates?' },
      paraphrases: ['Is the Linux update still running?', 'Is Software Updater on screen still downloading or "Installing updates…"?'],
      answer: yesNo(['downloading', 'installing'], ['restart', 'failed']),
    },
    {
      id: 'restart_needed', dial: 'phase',
      q: { type: 'noul', instructions: 'Does it say "The computer needs to restart to finish installing updates" on screen?' },
      answer: yesNo(['restart'], ['downloading', 'installing', 'failed']),
    },
    {
      id: 'could_not_install', dial: 'phase',
      q: { type: 'noul', instructions: 'Does it say "Could not install the upgrades"?' },
      answer: yesNo(['failed'], ['downloading', 'installing', 'restart']),
    },
    {
      id: 'updater_phase', dial: 'phase',
      q: {
        type: 'choice', instructions: 'What is Software Updater doing?',
        criteria: { downloading: 'downloading updates', installing: 'installing updates', restart: 'done, asking to restart', failed: 'failed, could not install' },
      },
      answer: f => f.state,
    },
    {
      id: 'download_count', dial: 'sub',
      q: { type: 'score', instructions: 'How many of the 61 updates have been downloaded?', criteria: ['under 30', '30–44', '45–54', '55 or more'] },
      // While installing it still reads "Downloading 61 of 61".
      answer: binned('downloaded', [30, 45, 55]),
    },
  ],
});
