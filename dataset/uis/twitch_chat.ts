// A Twitch stream with its chat: filler ("lol", "gg", "PogChamp") trickles in, then scripted viewer
// messages arrive every few seconds and scroll off the top after ~20 newer ones. The E2E task logs new
// chat without duplicates. The chat is bottom-anchored and clips its top, so a message counts only if
// it's inside the panel.

import { defineUi, seesItem } from '../lib/spec.ts';

export default defineUi({
  id: 'twitch_chat',
  demo: 'twitch_chat.html',
  useCases: ['twitch_chat'],
  runs: [{ outcome: 'success' }],
  states: ['filler', 'conversation'],
  read: () => {
    const pane = __ds.box('#log');
    const FILLER = ['bot_hunter', 'jjjjjjj', 'quiet_lurker', 'sam_from_ohio', 'xxsniperxx', 'not_a_bot_42'];
    // Where a message's text is (its padding can be clipped while the text is whole), and whether
    // the pane shows all of it, part of it, or none.
    const textBox = (d: Element) => { const r = document.createRange(); r.selectNodeContents(d); return r.getBoundingClientRect(); };
    const seen = (d: Element) => {
      const b = textBox(d);
      if (!pane || b.bottom <= pane.y || b.top >= pane.y + pane.h) return 'none';
      return b.top >= pane.y - 1 && b.bottom <= pane.y + pane.h + 1 ? 'all' : 'part';
    };
    const msgs = __ds.$$('#log .msg').map(d => ({ d, seen: seen(d) }));
    const shown = msgs.filter(m => m.seen === 'all').map(m => m.d);
    const cut = msgs.filter(m => m.seen === 'part').map(m => m.d);
    const who = (d: Element) => __ds.text(d.querySelector('.u'));
    const TESTS: Record<string, (d: Element) => boolean> = {
      mod: d => who(d) === 'mod_sarah', streamer: d => who(d) === 'KiraPlays', raid: d => /raid/i.test(__ds.text(d)),
    };
    const items: Record<string, { x: number; y: number; w: number; h: number } | null> = {};
    for (const [k, t] of Object.entries(TESTS)) {
      const d = [...shown].reverse().find(t);
      if (d) { const b = textBox(d); items[k] = { x: b.x, y: b.y, w: b.width, h: b.height }; } else items[k] = null;
    }
    const talk = (d: Element) => !FILLER.includes(who(d));
    return {
      // A half-hidden message at the top that would change an answer makes that answer unknowable.
      state: !shown.length ? null : shown.some(talk) ? 'conversation' : cut.some(talk) ? null : 'filler',
      values: {
        last: shown.length ? __ds.text(shown[shown.length - 1]) : null,
        cut: Object.keys(TESTS).filter(k => !items[k] && cut.some(TESTS[k])).join(','),
      },
      items,
    };
  },
  dials: {
    chat: '#log',
  },
  questions: [
    {
      id: 'mod_message', dial: 'chat',
      q: { type: 'noul', instructions: 'Is there a message from the moderator mod_sarah in the chat on screen?' },
      answer: f => String(f.values.cut).split(',').includes('mod') ? null : seesItem('mod')(f),
    },
    {
      id: 'streamer_message', dial: 'chat',
      q: { type: 'noul', instructions: 'Is there a message from KiraPlays in the chat on screen?' },
      answer: f => String(f.values.cut).split(',').includes('streamer') ? null : seesItem('streamer')(f),
    },
    {
      id: 'raid', dial: 'chat',
      q: { type: 'noul', instructions: 'Does anyone in the chat mention a raid?' },
      answer: f => String(f.values.cut).split(',').includes('raid') ? null : seesItem('raid')(f),
    },
    {
      id: 'only_filler', dial: 'chat',
      q: { type: 'noul', instructions: 'Is the chat only short filler like "lol", "gg" and "PogChamp", with no real conversation?' },
      paraphrases: ['Is the chat on screen still only short filler like "lol" and "gg"?'],
      answer: f => f.state === 'filler' ? 'yes' : 'no',
    },
  ],
  pairs: [
    {
      id: 'pair_new_messages', dial: 'chat',
      q: { type: 'noul', instructions: 'Is the newest chat message different in the first image than in the second?' },
      answer: (now, before) => now.values.last === null || before.values.last === null ? null
        : now.values.last !== before.values.last ? 'yes' : 'no',
    },
  ],
});
