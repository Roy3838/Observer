// Krita, full screen on a pen display: a house on a hill drawn in passes (Sketch, Lineart, Flats,
// Shading, Details), each adding its layer to the Layers panel, the pen cursor on each stroke and
// "N strokes" in the status bar. idle: the artist stops (the cursor still drifts and hovers tools,
// nothing is added); drawing: keeps drawing (silence). Whether the artist stopped can't be seen in one
// frame: pair questions compare the canvas with last loop's.

import { changed, defineUi, table } from '../lib/spec.ts';

export default defineUi({
  id: 'drawing_progress',
  demo: 'drawing_progress.html',
  useCases: ['no_progress', 'no_progress_drawing'],
  // An idle run has only a frame or two after the stop: a longer tail and more of them.
  runs: [{ outcome: 'idle', tailMs: 70_000, episodes: 6 }, { outcome: 'drawing', tailMs: 180_000 }],
  // Details starts only after every Shading stroke, later than any run gets to: a choice option, never a state.
  states: ['Sketch', 'Lineart', 'Flats', 'Shading'],
  read: () => {
    // Each row starts with a "visibility" icon, a ligature: only the row's own text nodes name it.
    const row = __ds.$('#layers .l');
    const top = row ? [...row.childNodes].filter(n => n.nodeType === Node.TEXT_NODE).map(n => n.textContent).join('').trim() : '';
    const n = __ds.text('#strokes').match(/^(\d+) strokes/);
    return {
      state: ['Sketch', 'Lineart', 'Flats', 'Shading', 'Details'].includes(top) ? top : null,
      values: { strokes: n ? Number(n[1]) : null },
    };
  },
  dials: {
    canvas: '#cv',
    layers: '#layers',
  },
  // A layer is added at the top of the list with each pass.
  growing: ['layers'],
  questions: [
    {
      id: 'has_lineart', dial: 'layers',
      q: { type: 'noul', instructions: 'Is there a "Lineart" layer in the Layers panel?' },
      answer: table({ Sketch: 'no', Lineart: 'yes', Flats: 'yes', Shading: 'yes' }),
    },
    {
      id: 'has_shading', dial: 'layers',
      q: { type: 'noul', instructions: 'Is there a "Shading" layer on screen?' },
      answer: table({ Sketch: 'no', Lineart: 'no', Flats: 'no', Shading: 'yes' }),
    },
    {
      id: 'top_layer', dial: 'layers',
      q: {
        type: 'choice', instructions: 'Which layer is at the top of the Layers panel?',
        criteria: { Sketch: 'Sketch', Lineart: 'Lineart', Flats: 'Flats', Shading: 'Shading', Details: 'Details' },
      },
      answer: f => f.state,
    },
  ],
  pairs: [
    {
      // The pen cursor moves when idle too: only strokes count.
      id: 'pair_new_strokes', dial: 'canvas',
      q: { type: 'noul', instructions: 'Has anything new been drawn on the canvas between these two screenshots?' },
      paraphrases: ['Is the drawing progressing between these screenshots (new strokes, not just the cursor moving)?'],
      answer: changed('strokes'),
    },
  ],
});
