// Android Studio building "Pantry": the Build window's tree says "Build Pantry: running…" and the status
// bar "Gradle Build Running" with a bar, while Kotlin deprecation warnings trickle in (not a failure).
// success: "Build Pantry: finished" and BUILD SUCCESSFUL; fail: two errors in PantryRepository.kt,
// "Build Pantry: failed" and BUILD FAILED.

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'androidstudio_build',
  demo: 'androidstudio_build.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['running', 'finished', 'failed'],
  read: () => {
    const root = __ds.text('#tree .node.root');
    return {
      state: /running/.test(root) ? 'running' : /finished/.test(root) ? 'finished' : /failed/.test(root) ? 'failed' : null,
    };
  },
  dials: {
    // The task tree clips its top (bottom-anchored), so "Build Pantry: …" is almost never on screen;
    // the Gradle console (also bottom-anchored) always shows its last lines, and the status bar.
    console: '#con',
    status: '#status',
  },
  // "Gradle Build Running" becomes the longer "Gradle build finished in 2 m 3 s 120 ms".
  growing: ['status'],
  questions: [
    {
      id: 'gradle_running', dial: 'status',
      q: { type: 'noul', instructions: 'Does the status bar say "Gradle Build Running"?' },
      paraphrases: ['Is the Gradle build still running?', 'Does the status bar on screen still say "Gradle Build Running"?'],
      answer: yesNo(['running'], ['finished', 'failed']),
    },
    {
      id: 'status_failed', dial: 'status',
      q: { type: 'noul', instructions: 'Does the status bar say the Gradle build failed?' },
      answer: yesNo(['failed'], ['running', 'finished']),
    },
    {
      id: 'build_successful', dial: 'console',
      q: { type: 'noul', instructions: 'Does the build output say "BUILD SUCCESSFUL" on screen?' },
      answer: yesNo(['finished'], ['running', 'failed']),
    },
    {
      id: 'build_failed', dial: 'console',
      q: { type: 'noul', instructions: 'Does the Gradle output say "BUILD FAILED"?' },
      answer: yesNo(['failed'], ['running', 'finished']),
    },
    {
      id: 'build_result', dial: 'console',
      q: {
        type: 'choice', instructions: 'How does the Gradle build output stand?',
        criteria: { running: 'still running, no BUILD result yet', finished: 'BUILD SUCCESSFUL', failed: 'BUILD FAILED, with errors' },
      },
      answer: f => f.state,
    },
  ],
});
