// A MacBook on battery, the user typing in Notes; the menu bar battery shows its percentage (~47%).
// It drains over the run; success: it reaches 10%, the icon turns red and a "Low Battery" notification
// appears; fail: the charger goes in at 31% (a bolt on the icon, the percentage climbs back). The E2E
// agent reads the percentage and keeps a history; pairs compare it with last loop's.

import { binned, defineUi, seesItem } from '../lib/spec.ts';

export default defineUi({
  id: 'macos_battery',
  demo: 'macos_battery.html',
  useCases: ['battery_low'],
  runs: [{ outcome: 'success' }, { outcome: 'fail', tailMs: 180_000 }],
  states: ['on_battery', 'low', 'charging'],
  read: () => {
    const b = __ds.$('.mac-battery');
    const pct = Number(__ds.text('.mac-battery .pct').replace('%', '')) || null;
    return {
      state: !b ? null : b.classList.contains('charging') ? 'charging' : b.classList.contains('low') ? 'low' : 'on_battery',
      values: { pct },
      items: { note: __ds.box('.mac-note') },
    };
  },
  dials: {
    battery: '.mac-battery',
    // The notification only comes at 10%: a crop where it lands (top right).
    note: '.mac-note',
  },
  questions: [
    {
      id: 'at_or_below_10', dial: 'battery',
      q: { type: 'noul', instructions: 'Is the battery at 10% or below?' },
      answer: f => f.values.pct === null ? null : (f.values.pct as number) <= 10 ? 'yes' : 'no',
    },
    {
      id: 'below_20', dial: 'battery',
      q: { type: 'noul', instructions: 'Does the battery percentage in the menu bar read below 20%?' },
      answer: f => f.values.pct === null ? null : (f.values.pct as number) < 20 ? 'yes' : 'no',
    },
    {
      id: 'charging', dial: 'battery',
      q: { type: 'noul', instructions: 'Is there a lightning bolt on the battery icon, showing it is charging?' },
      paraphrases: ['Is the Mac plugged in and charging?'],
      answer: f => f.state === 'charging' ? 'yes' : 'no',
    },
    {
      id: 'still_on_battery', dial: 'battery',
      q: { type: 'noul', instructions: 'Is the Mac still running on battery on screen, with no lightning bolt on the battery icon?' },
      answer: f => f.state === 'charging' ? 'no' : 'yes',
    },
    {
      id: 'level', dial: 'battery',
      q: { type: 'score', instructions: 'How much battery is left?', criteria: ['under 20%', '20–40%', '40–60%', 'over 60%'] },
      answer: binned('pct', [20, 40, 60]),
    },
    {
      id: 'low_battery_note', dial: 'note',
      q: { type: 'noul', instructions: 'Is there a "Low Battery" notification on screen?' },
      answer: seesItem('note'),
    },
  ],
  pairs: [
    {
      id: 'pair_went_down', dial: 'battery',
      q: { type: 'noul', instructions: 'Is the battery percentage lower in the first image than in the second?' },
      paraphrases: ['Has the battery gone down between these two screenshots?'],
      answer: (now, before) => now.values.pct === null || before.values.pct === null ? null
        : (now.values.pct as number) < (before.values.pct as number) ? 'yes' : 'no',
    },
  ],
});
