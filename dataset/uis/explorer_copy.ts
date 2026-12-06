// Windows 11 File Explorer copying 128 photos from Downloads to Backup (E:), the copy dialog in "More
// details" ("N% complete", speed graph, time / items remaining). success: the dialog closes and the
// photos show up in E:; fail: "1 Interrupted Action" / "There is not enough space on Backup (E:).";
// conflict: "Replace or Skip Files" (the copy waits for an answer).

import { binned, changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'explorer_copy',
  demo: 'explorer_copy.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'conflict' }],
  states: ['copying', 'done', 'conflict', 'no_space'],
  read: () => {
    const dlg = __ds.$('#dlg') as HTMLElement | null;
    const title = dlg ? __ds.text('#title') : '';
    return {
      state: !dlg ? 'done' : /Interrupted/.test(title) ? 'no_space' : /Replace or Skip/.test(title) ? 'conflict' : 'copying',
      values: { pct: dlg && dlg.dataset.pct ? Number(dlg.dataset.pct) : null },
    };
  },
  dials: {
    // The dialog (gone on success: crops then show where it was).
    dlg: '#dlg',
    files: '.files',
  },
  questions: [
    {
      id: 'still_copying', dial: 'dlg',
      q: { type: 'noul', instructions: 'Is the copy progress window ("% complete") still on screen?' },
      paraphrases: ['Are the files still copying to Backup (E:)?'],
      answer: yesNo(['copying'], ['done', 'conflict', 'no_space']),
    },
    {
      id: 'needs_answer', dial: 'dlg',
      q: { type: 'noul', instructions: 'Is Windows asking me something about the copy (replace or skip files, or an error)?' },
      answer: yesNo(['conflict', 'no_space'], ['copying', 'done']),
    },
    {
      id: 'no_space', dial: 'dlg',
      q: { type: 'noul', instructions: 'Does it say "There is not enough space on Backup (E:)."?' },
      answer: yesNo(['no_space'], ['copying', 'done', 'conflict']),
    },
    {
      id: 'context_done', dial: 'files',
      q: { type: 'noul', instructions: "I'm copying 128 photos from Downloads to Backup (E:). Is the copy window gone, with the photos showing in E:?" },
      answer: yesNo(['done'], ['copying', 'conflict', 'no_space']),
    },
    {
      id: 'copy_state', dial: 'dlg',
      q: {
        type: 'choice', instructions: 'What is the file copy doing?',
        criteria: { copying: 'still copying', done: 'finished, the window closed', conflict: 'asking to replace or skip a file', no_space: 'stopped, not enough space' },
      },
      answer: f => f.state,
    },
    {
      id: 'copy_progress', dial: 'dlg',
      q: { type: 'score', instructions: 'How far along is the copy?', criteria: ['under 25%', '25–50%', '50–75%', '75% or more'] },
      answer: binned('pct', [25, 50, 75]),
    },
  ],
  pairs: [
    {
      id: 'pair_progress_moved', dial: 'dlg',
      q: { type: 'noul', instructions: 'Has the "% complete" changed between these two screenshots?' },
      answer: changed('pct'),
    },
  ],
});
