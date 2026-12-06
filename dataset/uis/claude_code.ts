// Claude Code in a macOS Terminal, mid-task: tool calls stream into the log and a spinner line says
// "Migrating… (esc to interrupt · 7m 2s · ↓ 18.4k tokens)" above the input box. success: it runs the
// tests, says "Done. The billing module now uses…", "✻ Worked for …" and the empty prompt is back;
// fail: it stops on a permission prompt, "Bash command … Do you want to proceed? ❯ 1. Yes".

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'claude_code',
  demo: 'claude_code.html',
  useCases: ['claude_code_permission'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['working', 'done', 'permission'],
  read: () => {
    const done = __ds.$$('#log > div').find(d => /^⏺ Done\./.test(__ds.text(d)));
    return {
      state: __ds.$('#input .perm') ? 'permission' : __ds.text('#spinner') ? 'working'
        : __ds.$$('#log > div').some(d => /^✻ Worked for/.test(__ds.text(d))) ? 'done' : null,
      items: { done: done ? __ds.box(done) : null },
    };
  },
  dials: {
    bottom: '#spinner, #input',
    tail: '#log > div:nth-last-child(-n+8)',
  },
  // The input box becomes the taller permission prompt; the log scrolls on as Claude finishes, so
  // the crop chosen around its last lines keeps watching that region (answers rest on what it shows).
  growing: ['bottom', 'tail'],
  questions: [
    {
      id: 'working', dial: 'bottom',
      q: { type: 'noul', instructions: 'Is Claude Code still working, with a spinner line saying "esc to interrupt"?' },
      paraphrases: ['Is Claude Code still running?', 'Is the "esc to interrupt" spinner line still showing on screen?'],
      answer: yesNo(['working'], ['done', 'permission']),
    },
    {
      id: 'e2e_permission', dial: 'bottom',
      q: { type: 'noul', instructions: 'Is Claude Code asking "Do you want to proceed?"' },
      answer: yesNo(['permission'], ['working', 'done']),
    },
    {
      id: 'waiting_on_user', dial: 'bottom',
      q: { type: 'noul', instructions: 'Is Claude Code stopped and waiting for me, either finished or asking for permission?' },
      answer: yesNo(['done', 'permission'], ['working']),
    },
    {
      id: 'said_done', dial: 'tail',
      q: { type: 'noul', instructions: 'Does Claude\'s last message start with "Done."?' },
      // Finished, but the "Done." line isn't in the crop: the crop can't tell, no row.
      answer: f => f.state !== 'done' ? 'no' : f.sees('done') ? 'yes' : null,
    },
    {
      id: 'cc_status', dial: 'bottom',
      q: {
        type: 'choice', instructions: 'What is Claude Code doing?',
        criteria: { working: 'still working on the task', finished: 'finished, back at an empty prompt', permission: 'waiting for permission to run a command' },
      },
      answer: f => ({ working: 'working', done: 'finished', permission: 'permission' } as Record<string, string>)[f.state],
    },
  ],
});
