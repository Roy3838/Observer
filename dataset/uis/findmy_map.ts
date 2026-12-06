// Find My (People): a neighborhood map with family pins; Mom is selected, her pin at Hacker Way with a
// "Mom · Now" card, jittering a few pixels now and then like a GPS fix. moves: her pin jumps ~130 px
// down Infinite Loop (then on, every 20 s; Ada, Linus and Alan move too); stays: nobody moves.
// Any one frame of Mom's pin looks the same wherever she is: the E2E agent compares two crops
// ($SCREEN and $IMEMORY), so this UI is mostly pair questions.

import { defineUi, seesItem, yesNo } from '../lib/spec.ts';

const dist = (a: Record<string, unknown>, b: Record<string, unknown>) =>
  Math.hypot((a.momX as number) - (b.momX as number), (a.momY as number) - (b.momY as number));

export default defineUi({
  id: 'findmy_map',
  demo: 'findmy_map.html',
  useCases: ['findmy_moves'],
  // moves keeps going after the trigger (a hop every 20 s): a 70 s tail sees all four, so the pair
  // questions get real moves, not just the one at the trigger. A run has ~4 loop pairs across a hop:
  // 9 episodes of it.
  runs: [{ outcome: 'moves', tailMs: 70_000, episodes: 9 }, { outcome: 'stays', tailMs: 180_000 }],
  states: ['home', 'moved'],
  read: () => {
    const pin = __ds.box('#pins .pin:nth-child(2) .av');
    const place = __ds.text('#people .p:nth-child(2) small').split(' · ')[0];
    return {
      state: place === 'Hacker Way' ? 'home' : place ? 'moved' : null,
      values: {
        momX: pin ? pin.x + pin.w / 2 : null, momY: pin ? pin.y + pin.h / 2 : null,
        cam: (__ds.$('#world') as HTMLElement | null)?.style.transform ?? null, place,
      },
      items: { mompin: pin },
    };
  },
  dials: {
    mom: '#pins .pin:nth-child(2)',
    row: '#people .p:nth-child(2)',
  },
  // Mom's pin leaves the crop the agent made around it: that is what a move looks like.
  growing: ['mom'],
  questions: [
    {
      id: 'row_place', dial: 'row',
      q: { type: 'noul', instructions: `Does Mom's row in the sidebar say "Hacker Way"?` },
      paraphrases: ["Does Mom's row in the sidebar still say \"Hacker Way\" on screen?"],
      answer: yesNo(['home'], ['moved']),
    },
    {
      id: 'pin_in_view', dial: 'mom',
      q: { type: 'noul', instructions: 'Is the M pin on screen?' },
      answer: seesItem('mompin'),
    },
  ],
  pairs: [
    {
      // GPS jitter (a few px) is the same spot; the map panning is not.
      id: 'e2e_same_spot', dial: 'mom', e2e: 'findmy_moves stays',
      q: { type: 'noul', instructions: 'Are these two images the same location, with the M pin in exactly the same spot?' },
      answer: (now, before) => {
        if (now.values.momX === null || before.values.momX === null) return null;
        if (now.values.cam !== before.values.cam) return 'no';
        const d = dist(now.values, before.values);
        return d < 8 ? 'yes' : d > 30 ? 'no' : null;
      },
    },
    {
      id: 'pair_pin_moved', dial: 'mom',
      q: { type: 'noul', instructions: 'Has the M pin moved to a different spot between these two screenshots?' },
      answer: (now, before) => {
        if (now.values.momX === null || before.values.momX === null) return null;
        const d = dist(now.values, before.values);
        return now.values.cam !== before.values.cam || d > 30 ? 'yes' : d < 8 ? 'no' : null;
      },
    },
  ],
});
