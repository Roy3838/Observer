// Mercado Libre (México) "Seguir envío": "Estado del envío" says "Llega hoy" (⚡FULL), the stepper is
// at "En camino". success: green "Entregado"; delay: orange "Tu entrega está demorada" (a near miss);
// fail: red "No pudimos entregar tu paquete" with "Tengo un problema". The page is in Spanish, so
// some questions are too (the MCP writes in the user's language).

import { changed, defineUi, yesNo } from '../lib/spec.ts';

export default defineUi({
  id: 'mercadolibre_envio',
  demo: 'mercadolibre_envio.html',
  runs: [{ outcome: 'success' }, { outcome: 'delay', tailMs: 180_000 }, { outcome: 'fail' }],
  states: ['on_the_way', 'delivered', 'delayed', 'failed'],
  read: () => {
    const h = __ds.text('#headline');
    return {
      state: h === 'Entregado' ? 'delivered' : /demorada/.test(h) ? 'delayed' : /No pudimos/.test(h) ? 'failed' : 'on_the_way',
      values: { headline: h },
    };
  },
  dials: {
    // The whole "Estado del envío" section (full card width): the headline's length doesn't move it.
    status: '#status',
    steps: '#steps',
  },
  questions: [
    {
      id: 'still_today', dial: 'status',
      q: { type: 'noul', instructions: 'Does the shipment still say "Llega hoy" on screen?' },
      paraphrases: ['¿El envío sigue diciendo "Llega hoy" en pantalla?'],
      answer: yesNo(['on_the_way'], ['delivered', 'delayed', 'failed']),
    },
    {
      id: 'delivered', dial: 'status',
      q: { type: 'noul', instructions: 'Does the shipment status say "Entregado"?' },
      paraphrases: ['¿Ya dice "Entregado" el estado del envío?'],
      answer: yesNo(['delivered'], ['on_the_way', 'delayed', 'failed']),
    },
    {
      id: 'problem', dial: 'status',
      q: { type: 'noul', instructions: 'Is there an orange or red warning that the delivery is late or failed?' },
      answer: yesNo(['delayed', 'failed'], ['on_the_way', 'delivered']),
    },
    {
      id: 'context_delivered', dial: 'steps',
      q: { type: 'noul', instructions: 'Mercado Libre showed my package "En camino", arriving today. Has the last step turned into "Entregado"?' },
      answer: yesNo(['delivered'], ['on_the_way', 'delayed', 'failed']),
    },
    {
      id: 'ship_state', dial: 'status',
      q: {
        type: 'choice', instructions: 'What does "Estado del envío" say about the package?',
        criteria: { on_the_way: 'on its way, arriving today', delivered: 'delivered', delayed: 'the delivery is delayed', failed: 'it could not be delivered' },
      },
      answer: f => f.state,
    },
  ],
  pairs: [
    {
      id: 'pair_status_changed', dial: 'status',
      q: { type: 'noul', instructions: 'Has the shipment status headline changed between these two screenshots?' },
      answer: changed('headline'),
    },
  ],
});
