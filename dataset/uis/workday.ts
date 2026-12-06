// A Mac desktop where the user works in one full-screen app at a time, switching on a schedule: VS Code
// (typing), Gmail, Figma, Slack, back to VS Code, Gmail. The menu bar names the app. The E2E task logs
// what the user worked on every two minutes.

import { defineUi, table } from '../lib/spec.ts';

export default defineUi({
  id: 'workday',
  demo: 'workday.html',
  useCases: ['workday_notes'],
  runs: [{ outcome: 'success' }],
  // The schedule's last switch is at 330 s.
  durationMs: [340_000, 400_000],
  states: ['vscode', 'gmail', 'figma', 'slack'],
  read: () => {
    const on = ['vscode', 'gmail', 'figma', 'slack'].filter(id => __ds.$(`#${id}.on`));
    return { state: on.length === 1 ? on[0] : null };
  },
  dials: {
    screen: '#vscode.on, #gmail.on, #figma.on, #slack.on',
    appname: 'text:#appname',
  },
  // "Code" becomes "Google Chrome", "Figma", "Slack": the menu bar name changes width.
  growing: ['appname'],
  questions: [
    {
      id: 'coding', dial: 'screen',
      q: { type: 'noul', instructions: 'Is the user writing code in VS Code?' },
      paraphrases: ['Is the user still writing code in VS Code on screen?'],
      answer: table({ vscode: 'yes', gmail: 'no', figma: 'no', slack: 'no' }),
    },
    {
      id: 'email', dial: 'screen',
      q: { type: 'noul', instructions: 'Is Gmail on screen?' },
      paraphrases: ['Is Gmail still on screen?'],
      answer: table({ gmail: 'yes', vscode: 'no', figma: 'no', slack: 'no' }),
    },
    {
      id: 'which_app', dial: 'screen',
      q: {
        type: 'choice', instructions: 'Which app is the user working in?',
        criteria: { vscode: 'VS Code, writing code', gmail: 'Gmail, reading or writing email', figma: 'Figma, designing', slack: 'Slack, chatting with the team' },
      },
      answer: f => f.state,
    },
    {
      id: 'menu_app', dial: 'appname',
      q: {
        type: 'choice', instructions: 'Which app does the menu bar name?',
        criteria: { vscode: 'Code', gmail: 'Google Chrome', figma: 'Figma', slack: 'Slack' },
      },
      answer: f => f.state,
    },
  ],
  pairs: [
    {
      id: 'pair_same_app', dial: 'screen',
      q: { type: 'noul', instructions: 'Is the same app on screen in both images?' },
      answer: (now, before) => now.state === before.state ? 'yes' : 'no',
    },
  ],
});
