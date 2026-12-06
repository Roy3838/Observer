// Argo CD syncing payments-api: App health "Progressing" and Last sync "Syncing" (spinning icon) while
// new pods start. success: "Healthy" and "Sync OK"; fail: pods crash-loop, "Degraded" and "Sync failed".

import { defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'argocd_sync',
  demo: 'argocd_sync.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['syncing', 'synced', 'failed'],
  read: () => {
    const sync = __ds.text('#sync');
    return {
      state: /Syncing/.test(sync) ? 'syncing' : /Sync OK/.test(sync) ? 'synced' : /Sync failed/.test(sync) ? 'failed' : null,
      values: { health: __ds.text('#health').replace(/^\S+\s*/, '').trim() || __ds.text('#health') },
    };
  },
  dials: {
    sync: '#sync',
    health: '#health',
    panel: '#health, #sync',
  },
  questions: [
    {
      id: 'syncing', dial: 'sync',
      q: { type: 'noul', instructions: 'Does the Last sync say "Syncing"?' },
      paraphrases: ['Is the sync still showing "Syncing" on screen?', 'Does the Last sync on screen still say "Syncing"?'],
      answer: yesNo(['syncing'], ['synced', 'failed']),
    },
    {
      id: 'sync_ok', dial: 'sync',
      q: { type: 'noul', instructions: 'Does it say "Sync OK" on screen?' },
      answer: yesNo(['synced'], ['syncing', 'failed']),
    },
    {
      id: 'sync_failed', dial: 'sync',
      q: { type: 'noul', instructions: 'Does the Last sync say "Sync failed"?' },
      answer: yesNo(['failed'], ['syncing', 'synced']),
    },
    {
      id: 'degraded', dial: 'health',
      q: { type: 'noul', instructions: 'Is the App health "Degraded"?' },
      answer: f => /Degraded/.test(f.values.health as string) ? 'yes' : 'no',
    },
    {
      id: 'app_status', dial: 'panel',
      q: {
        type: 'choice', instructions: 'What is the state of the Argo CD app?',
        criteria: { syncing: 'Progressing / Syncing, still rolling out', healthy: 'Healthy and Sync OK', failed: 'Degraded or Sync failed' },
      },
      answer: f => ({ syncing: 'syncing', synced: 'healthy', failed: 'failed' } as Record<string, string>)[f.state],
    },
  ],
});
