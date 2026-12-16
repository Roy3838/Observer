import { ArrowUpRight } from 'lucide-react';

// Google's Appointment Schedule pages send X-Frame-Options: SAMEORIGIN,
// so they can't be embedded in an iframe here — link out instead.
const BOOKING_URL = 'https://calendar.app.google/6SBWRPcUX7HeaAVh7';

const INCLUDED = [
  { label: 'Seats', detail: 'A custom number of seats for your team.' },
  { label: 'Dashboard', detail: 'Know how it\'s being used' },
  { label: 'Support', detail: 'Direct technical assistance from the team that builds Observer.' },
  { label: 'Infrastructure', detail: 'Runs on your own infrastructure, local-first, so sensitive data stays in your control.' },
];

const EnterpriseSection = () => (
  <section className="py-20 md:py-32" id="enterprise">
    <div className="mx-auto px-6 max-w-5xl grid md:grid-cols-2 gap-12 md:gap-20 items-start">
      <div>
        <h2 className="text-3xl md:text-[2.75rem] font-medium tracking-[-0.035em] leading-[1.1] text-balance">
          Bringing Observer to your team?
        </h2>
        <p className="mt-4 mb-8 text-lg text-neutral-500">They save time, you save money.</p>
        <a
          href={BOOKING_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 rounded-full border border-neutral-300 px-5 py-2.5 hover:border-neutral-900 transition-colors"
        >
          Schedule a meeting<ArrowUpRight className="w-4 h-4" />
        </a>
      </div>
      <dl className="space-y-6">
        {INCLUDED.map(item => (
          <div key={item.label}>
            <dt className="font-medium">{item.label}</dt>
            <dd className="mt-1 text-neutral-500 leading-relaxed">{item.detail}</dd>
          </div>
        ))}
      </dl>
    </div>
  </section>
);

export default EnterpriseSection;
