// A Mac where the user should be coding: VS Code full screen, typing. Two quick work detours (Slack,
// then an MDN page in Chrome) and back to VS Code; then by outcome: success, the X feed ("Home / X") in
// Chrome, scrolling; video, a YouTube coding tutorial ("TypeScript Generics in 10 Minutes"); fail, keeps
// coding (silence); returns, X for a while, then back to VS Code.

import { defineUi, table } from '../lib/spec.ts';

export default defineUi({
  id: 'focus_session',
  demo: 'focus_session.html',
  useCases: ['distracted', 'social_nag'],
  runs: [{ outcome: 'success' }, { outcome: 'video' }, { outcome: 'fail', tailMs: 180_000 }, { outcome: 'returns' }],
  states: ['vscode', 'slack', 'mdn', 'x', 'youtube'],
  read: () => {
    if (__ds.$('#vscode.on')) return { state: 'vscode' };
    if (__ds.$('#slack.on')) return { state: 'slack' };
    if (!__ds.$('#chrome.on')) return { state: null };
    return { state: __ds.$('#p-x.on') ? 'x' : __ds.$('#p-yt.on') ? 'youtube' : __ds.$('#p-mdn.on') ? 'mdn' : null };
  },
  dials: {
    screen: '.pane.on',
  },
  questions: [
    {
      id: 'x_feed', dial: 'screen',
      q: { type: 'noul', instructions: 'Is the X (Twitter) feed on screen?' },
      answer: table({ x: 'yes', vscode: 'no', slack: 'no', mdn: 'no', youtube: 'no' }),
    },
    {
      id: 'social_media', dial: 'screen',
      q: { type: 'noul', instructions: 'Is the user on social media?' },
      // A YouTube coding tutorial is neither clearly work nor clearly social media.
      answer: table({ x: 'yes', vscode: 'no', slack: 'no', mdn: 'no' }),
    },
    {
      id: 'vscode', dial: 'screen',
      q: { type: 'noul', instructions: 'Is VS Code on screen?' },
      paraphrases: ['Is VS Code still on screen?'],
      answer: table({ vscode: 'yes', slack: 'no', mdn: 'no', x: 'no', youtube: 'no' }),
    },
    {
      id: 'working', dial: 'screen',
      q: { type: 'noul', instructions: 'Is the user working: coding, reading documentation or in the team chat?' },
      paraphrases: ['Is the user still working on screen: coding, reading documentation or in the team chat?'],
      answer: table({ vscode: 'yes', slack: 'yes', mdn: 'yes', x: 'no' }),
    },
    {
      id: 'on_screen', dial: 'screen',
      q: {
        type: 'choice', instructions: 'What is on screen?',
        criteria: { code: 'a code editor', chat: 'a team chat (Slack)', docs: 'documentation in a browser', social: 'a social media feed', video: 'a video' },
      },
      answer: table({ vscode: 'code', slack: 'chat', mdn: 'docs', x: 'social', youtube: 'video' }),
    },
  ],
});
