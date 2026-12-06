// A GitLab pipeline page: build, test, security and deploy stages of job pills, and the pipeline
// status badge under the title. The tests are running when the page loads. success: everything
// passes; fail: e2e-firefox fails and the rest is skipped; deploy_failed: deploy-production fails.

import { binned, defineUi, table, yesNo } from '../lib/spec.ts';

const DONE = ['passed', 'tests_failed', 'deploy_failed'];
const GOING = ['testing', 'scanning', 'deploying'];

export default defineUi({
  id: 'gitlab_pipeline',
  demo: 'gitlab_pipeline.html',
  useCases: ['deploy_after_tests'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'deploy_failed' }],
  states: ['testing', 'scanning', 'deploying', 'passed', 'tests_failed', 'deploy_failed'],
  read: () => {
    const jobs: Record<string, string> = {};
    for (const j of __ds.$$('#graph .job')) {
      const cls = [...(j.querySelector('svg.ic')?.classList ?? [])].find(c => c.startsWith('st-'));
      jobs[__ds.text(j.querySelector('.nm'))] = cls ? cls.slice(3) : '';
    }
    const TEST = ['unit-tests', 'lint', 'integration-tests', 'e2e-chrome', 'e2e-firefox'];
    const SEC = ['sast', 'dependency_scanning'];
    const DEP = ['deploy-staging', 'deploy-production'];
    const badge = __ds.text('#status').toLowerCase();
    const any = (names: string[], st: string) => names.some(n => jobs[n] === st);
    const all = (names: string[], st: string) => names.every(n => jobs[n] === st);
    const state = badge === 'passed' ? 'passed'
      : any(TEST, 'failed') ? 'tests_failed'
      : any(DEP, 'failed') ? 'deploy_failed'
      : !all(TEST, 'success') ? 'testing'
      : !all(SEC, 'success') ? 'scanning'
      : 'deploying';
    return {
      state,
      values: {
        badge,
        passed: Object.values(jobs).filter(s => s === 'success').length,
        testsRunning: any(TEST, 'running'),
        deployFailed: any(DEP, 'failed'),
      },
    };
  },
  dials: {
    badge: '#status',
    jobs: '#graph .job',
    tests: '#graph .stage:nth-child(2) .job',
    deploy: '#graph .stage:nth-child(4) .job',
  },
  questions: [
    {
      id: 'badge_running', dial: 'badge',
      q: { type: 'noul', instructions: "Does the pipeline status say 'Running'?" },
      paraphrases: ['Is the pipeline status badge still "Running" on screen?'],
      answer: yesNo(GOING, DONE),
    },
    {
      id: 'badge_failed', dial: 'badge',
      q: { type: 'noul', instructions: 'Does the pipeline status badge say "Failed" on screen?' },
      answer: yesNo(['tests_failed', 'deploy_failed'], ['passed', ...GOING]),
    },
    {
      id: 'badge_passed', dial: 'badge',
      q: { type: 'noul', instructions: 'Does the pipeline status say "Passed"?' },
      answer: yesNo(['passed'], ['tests_failed', 'deploy_failed', ...GOING]),
    },
    {
      id: 'tests_running', dial: 'tests',
      q: { type: 'noul', instructions: 'Is there a test job still showing the blue running icon on screen?' },
      paraphrases: ['Are any test jobs still running?', 'Is any test job on screen still running, with a blue running icon?'],
      answer: f => f.values.testsRunning ? 'yes' : 'no',
    },
    {
      id: 'deploy_failed', dial: 'deploy',
      q: { type: 'noul', instructions: 'Is there a red failed icon on "deploy-staging" or "deploy-production" on screen?' },
      paraphrases: ['Did a deploy job fail?'],
      answer: f => f.values.deployFailed ? 'yes' : 'no',
    },
    {
      // The shape the MCP writes for "tests pass, then the deploy fails" (deploy_after_tests).
      id: 'stage', dial: 'jobs',
      q: {
        type: 'choice', instructions: 'What stage is this pipeline in? Look only at test and deploy jobs.',
        criteria: {
          testing: 'any test job shows a blue running icon',
          tests_failed: 'a test job shows a red failed icon',
          tests_passed: 'every test job shows a green check, and no deploy job shows red',
          deploy_failed: 'a deploy job shows a red failed icon',
        },
      },
      answer: table({ testing: 'testing', tests_failed: 'tests_failed', scanning: 'tests_passed', deploying: 'tests_passed', passed: 'tests_passed', deploy_failed: 'deploy_failed' }),
    },
    {
      id: 'jobs_passed', dial: 'jobs',
      q: { type: 'score', instructions: "How many of the pipeline's 11 jobs show a green check?", criteria: ['0 to 3', '4 to 6', '7 to 9', '10 or 11'] },
      answer: binned('passed', [4, 7, 10]),
    },
  ],
});
