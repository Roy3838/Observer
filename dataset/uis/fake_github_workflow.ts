// A GitHub Actions run page (Observer's release workflow): the run icon by the title, a summary row
// (Status "In progress" / "Success" / "Failure", total duration, artifacts) and the job graph. When
// it ends a banner appears under the summary: green "Workflow cooked" or red "Workflow is cooked"
// (a job failed). overdue: it hangs on its step forever, only the clocks run (still In progress).

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'fake_github_workflow',
  demo: 'fake_github_workflow.html',
  useCases: ['github_fails'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'overdue' }],
  states: ['running', 'succeeded', 'failed'],
  read: () => {
    const s = __ds.text('#sum-text');
    return {
      state: s === 'In progress' ? 'running' : s === 'Success' ? 'succeeded' : s === 'Failure' ? 'failed' : null,
      items: { banner: __ds.box('#banner') },
    };
  },
  dials: {
    status: '.col:has(> #sum-text)',
    summary: '.col:has(> #sum-text), .col:has(> #sum-time), div:has(> #sum-art)',
    icon: '#hdr-status',
    // The end banner (green on success, red on failure) shows up under the summary at the end.
    banner: '#banner',
  },
  questions: [
    {
      id: 'e2e_run_status', dial: 'summary', e2e: 'github_fails fail',
      q: {
        type: 'choice', instructions: 'What does the run Status field show?',
        criteria: {
          failed: 'status shows failed, failure, cancelled, or a red X / error badge',
          running: 'status shows In progress or running',
          succeeded: 'status shows completed, success, or green check',
        },
      },
      answer: f => f.state,
    },
    {
      id: 'in_progress', dial: 'status',
      q: { type: 'noul', instructions: 'Does the Status say "In progress"?' },
      paraphrases: ['Is the GitHub Actions run still in progress?', 'Does the Status on screen still say "In progress"?'],
      answer: yesNo(['running'], ['succeeded', 'failed']),
    },
    {
      id: 'failure', dial: 'status',
      q: { type: 'noul', instructions: 'Does the Status say "Failure"?' },
      answer: yesNo(['failed'], ['running', 'succeeded']),
    },
    {
      id: 'spinner_icon', dial: 'icon',
      q: { type: 'noul', instructions: 'Is the run status icon a yellow spinner on screen, showing the run is still going?' },
      answer: yesNo(['running'], ['succeeded', 'failed']),
    },
    {
      id: 'red_banner', dial: 'banner',
      q: { type: 'noul', instructions: 'Is there a red "Workflow is cooked" banner on screen saying a job failed?' },
      answer: f => f.state !== 'failed' ? 'no' : f.sees('banner') ? 'yes' : null,
    },
  ],
});
