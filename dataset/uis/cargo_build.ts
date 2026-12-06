// A Rust build in the macOS Terminal (`cargo tauri build`): green "Compiling" lines and cargo's
// "Building [=====>   ] 612/732: ..." bar pinned under them. A build-script warning prints while it
// holds. success: "Finished", "Bundling" and back to the prompt; fail: error[E0308], "could not
// compile", ELIFECYCLE and back to the prompt.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'cargo_build',
  demo: 'cargo_build.html',
  useCases: ['rust_done'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['building', 'bundling', 'finished', 'failed'],
  read: () => {
    const bar = __ds.text('#bar');
    const lines = __ds.$$('#log > div');
    const prompt = /roy@MacBook-Pro app %/.test(__ds.text(lines[lines.length - 1]));
    const failed = lines.some(l => /could not compile/.test(__ds.text(l)));
    const n = bar.match(/\] (\d+)\/732/);
    const line = (re: RegExp) => { const l = lines.find(d => re.test(__ds.text(d))); return l ? __ds.box(l) : null; };
    return {
      state: /^Building/.test(bar) ? 'building' : prompt ? (failed ? 'failed' : 'finished') : 'bundling',
      values: { units: n ? Number(n[1]) : null },
      items: {
        mismatch: line(/^error\[E0308\]/), couldnt: line(/could not compile/),
        prompt: prompt ? __ds.box(lines[lines.length - 1]) : null,
      },
    };
  },
  dials: {
    bar: '#bar',
    tail: '#log > div:nth-last-child(-n+6)',
  },
  // When the Building bar goes the log moves down a line: the crop chosen while it built keeps
  // watching the same region, and answers rest on the lines it shows.
  growing: ['tail'],
  questions: [
    {
      id: 'e2e_building', dial: 'bar', e2e: 'rust_done success',
      q: { type: 'noul', instructions: 'Does the text say Building?' },
      answer: yesNo(['building'], ['bundling', 'finished', 'failed']),
    },
    {
      id: 'progress_bar', dial: 'bar',
      q: { type: 'noul', instructions: 'Is cargo\'s "Building [=====>" progress bar still on screen?' },
      paraphrases: ['Is the Rust build still compiling?', 'Is the Rust build still compiling on screen, with "Building" and a progress bar?'],
      answer: yesNo(['building'], ['bundling', 'finished', 'failed']),
    },
    {
      id: 'compile_error', dial: 'tail',
      q: { type: 'noul', instructions: 'Is there a red "error" from the compiler on screen?' },
      answer: f => {
        if (f.state !== 'failed') return 'no';
        const a = f.sees('mismatch'), b = f.sees('couldnt');
        return a || b ? 'yes' : a === null || b === null ? null : 'no';
      },
    },
    {
      id: 'prompt_back', dial: 'tail',
      q: { type: 'noul', instructions: 'Is the terminal back at the shell prompt, with the build over?' },
      // Over but the prompt line is below the crop: the crop can't tell, no row.
      answer: f => f.state === 'finished' || f.state === 'failed' ? (f.sees('prompt') ? 'yes' : null) : 'no',
    },
    {
      id: 'terminal_status', dial: 'tail',
      q: {
        type: 'choice', instructions: 'What does the terminal show?',
        criteria: {
          building: 'still compiling crates, with the Building progress bar',
          finished: 'Finished, bundles built, back at the prompt',
          failed: 'a compile error, could not compile, back at the prompt',
        },
      },
      answer: f => f.state === 'building' ? 'building'
        : f.state === 'finished' ? (f.sees('prompt') ? 'finished' : null)
        : f.state === 'failed' ? (f.sees('prompt') && (f.sees('mismatch') || f.sees('couldnt')) ? 'failed' : null) : null,
    },
  ],
});
