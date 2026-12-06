// A Vercel production deployment: Status "Building" with a spinner on "Build Logs" while the logs run.
// success: Status "Ready" and green checks; fail: Status "Error", a red icon on Build Logs and a
// banner 'Command "npm run build" exited with 1'.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'vercel_deploy',
  demo: 'vercel_deploy.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['building', 'ready', 'error'],
  read: () => {
    const s = __ds.text('#status');
    return {
      state: s === 'Building' ? 'building' : s === 'Ready' ? 'ready' : s === 'Error' ? 'error' : null,
      items: { banner: __ds.box('#banner') },
    };
  },
  dials: {
    status: '.val:has(#status)',
    build: '.acc:has(#ic-build)',
    // Hidden until the build fails; earlier frames of a fail run show the logs where it will be.
    banner: '#banner',
  },
  questions: [
    {
      id: 'status_building', dial: 'status',
      q: { type: 'noul', instructions: 'Does the deployment Status say "Building"?' },
      paraphrases: ['Is the deployment Status still "Building" on screen?'],
      answer: yesNo(['building'], ['ready', 'error']),
    },
    {
      id: 'status_ready', dial: 'status',
      q: { type: 'noul', instructions: 'Does the Status say "Ready" on screen?' },
      answer: yesNo(['ready'], ['building', 'error']),
    },
    {
      id: 'status_error', dial: 'status',
      q: { type: 'noul', instructions: 'Is the deployment Status "Error"?' },
      answer: yesNo(['error'], ['building', 'ready']),
    },
    {
      id: 'build_spinner', dial: 'build',
      q: { type: 'noul', instructions: 'Is there a spinner next to "Build Logs", showing the build is still running?' },
      paraphrases: ['Is the build still running on screen, with a spinner next to "Build Logs"?'],
      answer: yesNo(['building'], ['ready', 'error']),
    },
    {
      id: 'error_banner', dial: 'banner',
      q: { type: 'noul', instructions: `Is there a red banner saying 'Command "npm run build" exited with 1'?` },
      answer: f => f.state === 'error' ? seesItem('banner')(f) : 'no',
    },
    {
      id: 'deploy_status', dial: 'status',
      q: {
        type: 'choice', instructions: 'What is the Vercel deployment status?',
        criteria: { building: 'Building, still in progress', ready: 'Ready, deployed', error: 'Error, the build failed' },
      },
      answer: f => f.state,
    },
  ],
});
