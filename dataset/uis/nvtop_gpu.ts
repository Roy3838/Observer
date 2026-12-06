// nvtop on a training rig (GNOME Terminal): RTX 4090 header, clocks / TEMP / FAN / POW, the GPU and
// MEM meters, the GPU% / mem% plot and the process table with "python train.py" at ~97%. success:
// training exits (it leaves the table, GPU 0%, memory freed, cooling); fail: the GPU heats past the
// slowdown threshold (90 °C here): TEMP turns red and the clock drops.

import { binned, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'nvtop_gpu',
  demo: 'nvtop_gpu.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['training', 'hot', 'idle'],
  read: () => {
    const temp = parseInt(__ds.text('#temp'));
    const meters = __ds.text('#l3');
    const util = Number((meters.match(/(\d+)%\]/) ?? [])[1]);
    const mem = meters.match(/([\d.]+)Gi\/([\d.]+)Gi/);
    return {
      state: !__ds.$('#train') ? 'idle' : temp >= 90 ? 'hot' : 'training',
      values: { temp, util, memPct: mem ? Number(mem[1]) / Number(mem[2]) * 100 : null },
    };
  },
  dials: {
    // Text extents: the lines are fixed-width (padded numbers), not the terminal's full width.
    header: 'text:#dev > div',
    temp: 'text:#l2',
    plot: '#plot',
    procs: '#procs',
  },
  questions: [
    {
      id: 'still_training', dial: 'procs',
      q: { type: 'noul', instructions: 'Is "python train.py" still in the process list on screen?' },
      paraphrases: ['Is the training process still running on the GPU on screen?'],
      answer: yesNo(['training', 'hot'], ['idle']),
    },
    {
      id: 'temp_red', dial: 'temp',
      q: { type: 'noul', instructions: 'Is the GPU TEMP reading shown in red?' },
      answer: yesNo(['hot'], ['training', 'idle']),
    },
    {
      id: 'gpu_idle', dial: 'header',
      q: { type: 'noul', instructions: 'Is the GPU utilization meter near 0%?' },
      answer: f => Number.isNaN(f.values.util) ? null : (f.values.util as number) <= 5 ? 'yes' : 'no',
    },
    {
      id: 'mem_full', dial: 'header',
      q: { type: 'noul', instructions: 'Is the GPU memory (MEM) more than 90% full?' },
      answer: f => f.values.memPct === null ? null : (f.values.memPct as number) > 90 ? 'yes' : 'no',
    },
    {
      id: 'temp_level', dial: 'temp',
      q: { type: 'score', instructions: 'How hot is the GPU, by its TEMP reading?', criteria: ['under 60°C', '60–75°C', '75–85°C', '85°C or more'] },
      answer: binned('temp', [60, 75, 85]),
    },
    {
      id: 'gpu_state', dial: 'header',
      q: {
        type: 'choice', instructions: 'What state is the GPU in?',
        criteria: { busy: 'busy at a normal temperature', hot: 'busy with the temperature in the red', idle: 'idle, near 0% utilization' },
      },
      answer: f => ({ training: 'busy', hot: 'hot', idle: 'idle' } as Record<string, string>)[f.state],
    },
  ],
  pairs: [
    {
      id: 'pair_hotter', dial: 'temp',
      q: { type: 'noul', instructions: 'Is the GPU temperature higher in the first image than in the second?' },
      answer: (now, before) => Number.isNaN(now.values.temp) || Number.isNaN(before.values.temp) ? null
        : (now.values.temp as number) > (before.values.temp as number) ? 'yes' : 'no',
    },
  ],
});
