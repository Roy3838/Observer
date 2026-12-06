// Bambu Studio's Device tab, an X1 Carbon printing a dragon: stage "Printing", a green bar, the bold
// green percentage, "Layer: 143/310" and "-1h23min". success: the last layer, "Finished" at 100%;
// fail: the AMS runs out, "Paused (filament ran out)", a red HMS message and an "Error" dialog;
// change: a planned "Changing filament" (the bar holds), then it prints on: a near miss.

import { binned, changed, defineUi, seesItem, yesNo } from '../lib/spec.ts';

const ALL = ['printing', 'changing', 'finished', 'runout'];
const but = (...yes: string[]) => yesNo(yes, ALL.filter(s => !yes.includes(s)));

export default defineUi({
  id: 'bambu_print',
  demo: 'bambu_print.html',
  runs: [{ outcome: 'success' }, { outcome: 'fail' }, { outcome: 'change', tailMs: 180_000 }],
  states: ALL,
  read: () => {
    const stage = __ds.text('#stage');
    const err = __ds.$('#err.show'), dlg = __ds.$('#dlg.show');
    return {
      state: ({ Printing: 'printing', 'Changing filament': 'changing', Finished: 'finished', 'Paused (filament ran out)': 'runout' } as Record<string, string>)[stage] ?? null,
      values: {
        pct: Number(__ds.text('#pct').replace('%', '')),
        layer: Number((__ds.text('#layer').match(/Layer: (\d+)/) ?? [])[1]),
      },
      items: { err: err ? __ds.box(err) : null, dlg: dlg ? __ds.box(dlg) : null },
    };
  },
  dials: {
    // The progress block: stage, finish time, bar, percentage, layers and the (reserved) HMS line.
    progress: '.task .info',
    // The percentage / layers / time-left row (full width: its text changes length).
    numbers: '#numrow',
    stage: '#stagerow',
    // The error dialog only exists at a runout: a crop where it lands.
    dialog: '#dlg',
  },
  questions: [
    {
      id: 'still_printing', dial: 'progress',
      q: { type: 'noul', instructions: 'Does the print stage on screen still say "Printing"?' },
      paraphrases: ['Is the 3D print still in progress on screen, with the stage reading "Printing"?'],
      answer: but('printing'),
    },
    {
      id: 'paused', dial: 'progress',
      q: { type: 'noul', instructions: 'Is the print paused on screen, with a "Paused" stage or a red error message?' },
      paraphrases: ['The Bambu Studio print "Articulated_Dragon_PLA_0.2mm.3mf" was printing. Has it stopped with a pause or an error?'],
      answer: but('runout'),
    },
    {
      id: 'finished', dial: 'numbers',
      q: { type: 'noul', instructions: 'Does the print progress say "Finished"?' },
      answer: but('finished'),
    },
    {
      id: 'stage_text', dial: 'stage',
      q: { type: 'noul', instructions: 'Does the stage say "Changing filament"?' },
      answer: but('changing'),
    },
    {
      id: 'error_dialog', dial: 'dialog',
      q: { type: 'noul', instructions: 'Is there an "Error" dialog on screen saying the filament has run out?' },
      answer: f => f.state === 'runout' ? seesItem('dlg')(f) : 'no',
    },
    {
      id: 'print_state', dial: 'progress',
      q: {
        type: 'choice', instructions: 'What is the printer doing?',
        criteria: { printing: 'printing normally', changing: 'changing filament', finished: 'the print is finished', stopped: 'paused or stopped with an error' },
      },
      answer: f => ({ printing: 'printing', changing: 'changing', finished: 'finished', runout: 'stopped' } as Record<string, string>)[f.state],
    },
    {
      id: 'progress_level', dial: 'numbers',
      q: { type: 'score', instructions: 'How far along is the print, by its percentage?', criteria: ['under 25%', '25% to 50%', '50% to 75%', '75% or more'] },
      answer: binned('pct', [25, 50, 75]),
    },
  ],
  pairs: [
    {
      id: 'pair_layer_moved', dial: 'numbers',
      q: { type: 'noul', instructions: 'Has the layer count gone up between these two screenshots?' },
      answer: changed('layer'),
    },
  ],
});
