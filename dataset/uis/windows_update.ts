// Windows 11 Settings > Windows Update: the 2026-11 cumulative update (KB5132061) goes "Downloading -
// N%" → "Pending install" → "Installing - N%". success: every row "Pending restart" and the header
// "Restart required" with [Restart now]; fail: "Install error - 0x800f0922" with [Retry] and "There
// were some problems installing updates, but we'll try again later."

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'windows_update',
  demo: 'windows_update.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['downloading', 'pending', 'installing', 'restart', 'error'],
  read: () => {
    const s = __ds.text('#s1');
    const m = s.match(/ - (\d+)%$/);
    return {
      state: /^Downloading/.test(s) ? 'downloading' : /^Installing/.test(s) ? 'installing' : s === 'Pending install' ? 'pending'
        : s === 'Pending restart' ? 'restart' : 'error',
      values: { pct: m ? Number(m[1]) : null, status: s },
    };
  },
  dials: {
    // The KB5132061 row (full card width; its bar's space is always reserved).
    update: '#u1',
    header: '#hdr',
    rows: '#rows',
  },
  questions: [
    {
      id: 'still_working', dial: 'update',
      q: { type: 'noul', instructions: 'Is the KB5132061 cumulative update still downloading or installing on screen?' },
      paraphrases: ['Is Windows Update still working on the 2026-11 cumulative update?'],
      answer: yesNo(['downloading', 'pending', 'installing'], ['restart', 'error']),
    },
    {
      id: 'restart_required', dial: 'header',
      q: { type: 'noul', instructions: 'Does Windows Update say "Restart required"?' },
      answer: yesNo(['restart'], ['downloading', 'pending', 'installing', 'error']),
    },
    {
      id: 'install_error', dial: 'update',
      q: { type: 'noul', instructions: 'Does the KB5132061 update show "Install error"?' },
      answer: yesNo(['error'], ['downloading', 'pending', 'installing', 'restart']),
    },
    {
      id: 'context_restart', dial: 'rows',
      q: { type: 'noul', instructions: 'Windows Update was installing the 2026-11 cumulative update. Do the updates now say "Pending restart"?' },
      answer: yesNo(['restart'], ['downloading', 'pending', 'installing', 'error']),
    },
    {
      id: 'update_state', dial: 'update',
      q: {
        type: 'choice', instructions: 'What does the status of the KB5132061 update say?',
        criteria: { downloading: 'downloading', waiting: 'pending install', installing: 'installing', restart: 'pending restart', error: 'install error' },
      },
      answer: f => ({ downloading: 'downloading', pending: 'waiting', installing: 'installing', restart: 'restart', error: 'error' } as Record<string, string>)[f.state],
    },
    {
      id: 'step_progress', dial: 'update',
      q: { type: 'score', instructions: 'What percentage does the KB5132061 update show for its current step?', criteria: ['under 25%', '25–50%', '50–75%', '75% or more'] },
      answer: binned('pct', [25, 50, 75]),
    },
  ],
  pairs: [
    {
      id: 'pair_status_changed', dial: 'update',
      q: { type: 'noul', instructions: 'Has the status text of the KB5132061 update changed between these two screenshots?' },
      answer: changed('status'),
    },
  ],
});
