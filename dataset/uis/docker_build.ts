// `docker compose --progress=plain up --build -d` in a Terminal: postgres layers downloading with
// [=====>   ] bars, then BuildKit's "#N [api …]" steps with "DONE 0.4s" all along (none of which is
// the build being over). success: the containers start ("Container api-api-1  Started") and the
// prompt comes back; fail: `RUN npm ci` fails ("failed to solve … exit code: 1"); pull: the layer
// download times out ("Error response from daemon … i/o timeout").

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'docker_build',
  demo: 'docker_build.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'pull' }],
  states: ['pulling', 'building', 'up', 'build_failed', 'pull_failed'],
  read: () => {
    const lines = __ds.$$('#log > div').map(d => __ds.text(d));
    const has = (re: RegExp) => lines.some(l => re.test(l));
    const ended = !!__ds.$('#log .cursor');
    return {
      state: ended
        ? (has(/^failed to solve/) ? 'build_failed' : has(/^Error response from daemon/) ? 'pull_failed' : has(/Container api-api-1 Started/) ? 'up' : null)
        : has(/^#0 building/) ? 'building' : 'pulling',
    };
  },
  dials: {
    tail: '#log > div:nth-last-child(-n+6)',
  },
  questions: [
    {
      id: 'still_running', dial: 'tail',
      q: { type: 'noul', instructions: 'Is docker compose still running, with no shell prompt back yet?' },
      paraphrases: ['Is the docker build still going?', 'Is the docker build still running on screen, with no shell prompt back yet?'],
      answer: yesNo(['pulling', 'building'], ['up', 'build_failed', 'pull_failed']),
    },
    {
      id: 'prompt_back', dial: 'tail',
      q: { type: 'noul', instructions: 'Is the terminal back at the shell prompt on screen?' },
      answer: yesNo(['up', 'build_failed', 'pull_failed'], ['pulling', 'building']),
    },
    {
      id: 'failed_to_solve', dial: 'tail',
      q: { type: 'noul', instructions: 'Does the output end with "failed to solve"?' },
      answer: yesNo(['build_failed'], ['pulling', 'building', 'up', 'pull_failed']),
    },
    {
      id: 'containers_started', dial: 'tail',
      q: { type: 'noul', instructions: 'Does it say "Container api-api-1 Started"?' },
      answer: yesNo(['up'], ['pulling', 'building', 'build_failed', 'pull_failed']),
    },
    {
      id: 'compose_status', dial: 'tail',
      q: {
        type: 'choice', instructions: 'What does the docker compose output show?',
        criteria: {
          pulling: 'still pulling images: Downloading bars, Pull complete',
          building: 'building the image: #N steps with DONE',
          up: 'containers Started and back at the prompt',
          failed: 'an error (failed to solve, Error response from daemon) and back at the prompt',
        },
      },
      answer: f => ({ pulling: 'pulling', building: 'building', up: 'up', build_failed: 'failed', pull_failed: 'failed' } as Record<string, string>)[f.state],
    },
  ],
});
