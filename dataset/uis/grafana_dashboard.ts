// A Grafana dashboard (dark) for payments-api: CPU Busy / RAM / Request Rate / p95 stat panels
// colored by threshold (green, red from 80), a "CPU Usage" time series with a dashed red threshold
// line at 80%, and an "Alert rules" list (HighCPUUsage: Normal / Pending / Firing). fail: CPU climbs
// past 80, the rule goes Pending and a minute later Firing; spike: CPU pokes over 80 for ~40 s, the
// rule goes Pending and back to Normal without firing (a near miss).

import { binned, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'grafana_dashboard',
  demo: 'grafana_dashboard.html',
  runs: [{ outcome: 'fail' }, { outcome: 'spike', tailMs: 180_000 }],
  states: ['normal', 'pending', 'firing'],
  read: () => {
    const tag = __ds.text('#cpu-tag');
    return {
      state: ({ Normal: 'normal', Pending: 'pending', Firing: 'firing' } as Record<string, string>)[tag] ?? null,
      values: {
        cpu: parseFloat(__ds.text('#cpu')),
        peak: Number((__ds.$('#ts') as HTMLElement | null)?.dataset.peak),
      },
    };
  },
  dials: {
    rule: '#rule-cpu',
    cpu: '#p-cpu',
    chart: '#p-ts',
  },
  questions: [
    {
      id: 'still_normal', dial: 'rule',
      q: { type: 'noul', instructions: 'Does the HighCPUUsage alert rule on screen still say "Normal"?' },
      paraphrases: ['Is the HighCPUUsage alert still in the green "Normal" state on screen?'],
      answer: yesNo(['normal'], ['pending', 'firing']),
    },
    {
      id: 'firing', dial: 'rule',
      q: { type: 'noul', instructions: 'Is the HighCPUUsage alert "Firing"?' },
      answer: yesNo(['firing'], ['normal', 'pending']),
    },
    {
      id: 'context_changed', dial: 'rule',
      q: { type: 'noul', instructions: 'The Grafana alert rule HighCPUUsage showed "Normal". Has it changed to "Pending" or "Firing"?' },
      answer: yesNo(['pending', 'firing'], ['normal']),
    },
    {
      id: 'alert_state', dial: 'rule',
      q: {
        type: 'choice', instructions: 'What state is the HighCPUUsage alert rule in?',
        criteria: { normal: 'Normal (green)', pending: 'Pending (orange)', firing: 'Firing (red)' },
      },
      answer: f => f.state,
    },
    {
      id: 'cpu_red', dial: 'cpu',
      q: { type: 'noul', instructions: 'Is the CPU Busy value on screen shown in red?' },
      answer: f => Number.isNaN(f.values.cpu) ? null : (f.values.cpu as number) >= 80 ? 'yes' : 'no',
    },
    {
      id: 'cpu_level', dial: 'cpu',
      q: { type: 'score', instructions: 'How busy is the CPU, by the CPU Busy panel?', criteria: ['under 50%', '50% to 70%', '70% to 80%', '80% or more'] },
      answer: binned('cpu', [50, 70, 80]),
    },
    {
      id: 'over_line', dial: 'chart',
      q: { type: 'noul', instructions: 'Does the CPU Usage line on screen go above the red dashed threshold line?' },
      answer: f => Number.isNaN(f.values.peak) ? null : (f.values.peak as number) >= 80 ? 'yes' : 'no',
    },
  ],
  pairs: [
    {
      id: 'pair_cpu_up', dial: 'cpu',
      q: { type: 'noul', instructions: 'Is the CPU Busy value higher in the first image than in the second?' },
      answer: (now, before) => typeof now.values.cpu !== 'number' || typeof before.values.cpu !== 'number' ? null
        : (now.values.cpu as number) > (before.values.cpu as number) ? 'yes' : 'no',
    },
  ],
});
