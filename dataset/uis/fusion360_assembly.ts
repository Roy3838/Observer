// Autodesk Fusion opening a large assembly from the cloud: an "Opening" dialog with a bar and
// "Loading components (412 of 1,206) 34%", the browser tree filling in with spinners on the
// components still loading. success: the dialog closes and the gearbox appears; fail: an Error dialog
// ("could not be opened … failed to download") and red error icons in the tree.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'fusion360_assembly',
  demo: 'fusion360_assembly.html',
  useCases: ['fusion360_done'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['loading', 'opened', 'failed'],
  read: () => {
    const body = __ds.$('#body');
    return {
      state: body?.classList.contains('failed') ? 'failed' : body?.classList.contains('loaded') ? 'opened' : 'loading',
      values: {
        spinners: __ds.$$('#tree .spin').length,
        errors: __ds.$$('#tree .loading .ms').filter(s => __ds.text(s) === 'error').length,
      },
      items: { error: __ds.box('.dlg.err') },
    };
  },
  dials: {
    dialog: '.dlg.open',
    progress: '.dlg.open .sub',
    tree: '#tree',
  },
  questions: [
    {
      id: 'e2e_loading_pct', dial: 'progress', e2e: 'fusion360_done fail',
      q: { type: 'noul', instructions: "Is there loading progress text with a percentage below 100% on screen, like 'Loading components'?" },
      answer: yesNo(['loading'], ['opened', 'failed']),
    },
    {
      id: 'opening_dialog', dial: 'dialog',
      q: { type: 'noul', instructions: 'Is the "Opening" dialog with its progress bar still showing?' },
      paraphrases: ['Is Fusion still opening the design?', 'Is the "Opening" dialog still on screen, with its progress bar?'],
      answer: yesNo(['loading'], ['opened', 'failed']),
    },
    {
      id: 'error_dialog', dial: 'dialog',
      q: { type: 'noul', instructions: 'Is there an Error dialog saying the design could not be opened?' },
      answer: seesItem('error'),
    },
    {
      id: 'tree_spinners', dial: 'tree',
      q: { type: 'noul', instructions: 'Are components in the browser tree on screen still loading, with spinners next to them?' },
      answer: f => (f.values.spinners as number) > 0 ? 'yes' : 'no',
    },
    {
      id: 'tree_errors', dial: 'tree',
      q: { type: 'noul', instructions: 'Are there red error icons next to components in the browser tree?' },
      answer: f => (f.values.errors as number) > 0 ? 'yes' : 'no',
    },
  ],
});
