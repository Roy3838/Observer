// A Pokémon MMO client grinding wild battles with an Alolan Raichu: wild Pokémon (one, or a horde of
// five) in the Battle List, Raichu knocks them out, the next battle starts. Players brag about shinies
// in chat along the way ("SHINY ZUBAT!!!": not on this screen). success: a shiny Golbat appears (other
// colors, sparkles, "★ Golbat" in the Battle List) and waits; fail: "Connection lost".

import { defineUi, seesItem, table, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'pokemon_battle',
  demo: 'pokemon_battle.html',
  useCases: ['shiny'],
  runs: [{ outcome: 'success' }, { outcome: 'fail' }],
  states: ['battle', 'between', 'shiny', 'disconnected'],
  read: () => {
    const dc = (__ds.$('#dc') as HTMLElement | null)?.style.display === 'grid';
    const brag = __ds.$$('#chat > div').find(d => /shiny/i.test(__ds.text(d)));
    return {
      state: dc ? 'disconnected' : __ds.$('#foes .foe.shiny') ? 'shiny' : __ds.$('#foes .foe') ? 'battle' : 'between',
      items: { brag: brag ? __ds.box(brag) : null },
    };
  },
  dials: {
    list: '.list',
    chat: '#chat',
    game: '#game',
  },
  questions: [
    {
      id: 'shiny_in_list', dial: 'list',
      q: { type: 'noul', instructions: 'Is there a shiny Pokémon in the Battle List (a ★ before its name)?' },
      answer: table({ shiny: 'yes', battle: 'no', between: 'no' }),
    },
    {
      id: 'shiny_on_screen', dial: 'game',
      q: { type: 'noul', instructions: 'Is there a shiny wild Pokémon in this battle, with unusual colors and sparkles?' },
      paraphrases: ['Is a shiny Pokémon in the battle on screen? (A shiny mentioned in chat does not count.)'],
      answer: table({ shiny: 'yes', battle: 'no', between: 'no' }),
    },
    {
      id: 'connection_lost', dial: 'game',
      q: { type: 'noul', instructions: 'Does the game say "Connection lost"?' },
      answer: yesNo(['disconnected'], ['battle', 'between', 'shiny']),
    },
    {
      id: 'still_connected', dial: 'game',
      q: { type: 'noul', instructions: 'Is the game still running on screen, with no "Connection lost" box?' },
      answer: yesNo(['battle', 'between', 'shiny'], ['disconnected']),
    },
    {
      id: 'chat_brag', dial: 'chat',
      q: { type: 'noul', instructions: 'Does someone in the chat mention a shiny?' },
      answer: seesItem('brag'),
    },
    {
      id: 'game_state', dial: 'game',
      q: {
        type: 'choice', instructions: 'What is happening in the game?',
        criteria: { battle: 'a normal wild battle', shiny: 'a shiny wild Pokémon appeared', between: 'between battles, no wild Pokémon', disconnected: 'disconnected from the server' },
      },
      answer: f => f.state,
    },
  ],
});
