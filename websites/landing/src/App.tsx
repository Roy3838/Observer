import { Link } from 'react-router-dom';
import { Github, ArrowRight } from 'lucide-react';
import ObserverLanding from './ObserverLanding';
import DownloadsSection from './DownloadsSection';
import EnterpriseSection from './EnterpriseSection';
import GithubStars from './GithubStars';
import UseCaseShowcase from './UseCaseShowcase';

// The two local engines behind every demo in the showcase.
const ENGINES = [
  { logo: '/logos/transformersjs.svg', alt: 'Transformers.js', h: 'h-7', title: 'In your browser', text: 'Run AI in a browser tab and leave it monitoring.',
    facts: [['Runs on', 'WebGPU, in your tab'], ['Install', 'Nothing'], ['Your screen', 'Stays on your machine']],
    href: 'https://app.observer-ai.com', cta: 'Open the web app' },
  { logo: '/logos/llama-cpp.svg', alt: 'llama.cpp', h: 'h-9', title: 'In the desktop app', text: 'Download the app to run AI with Metal acceleration.',
    facts: [['Runs on', 'Metal, on your computer'], ['Install', 'Desktop app'], ['Your screen', 'Stays on your machine']],
    href: '#downloads', cta: 'Download Observer' },
];

const FOOTER_LINKS = [
  { href: 'https://github.com/Roy3838/Observer', label: 'GitHub' },
  { href: 'https://discord.gg/wnBb7ZQDUC', label: 'Discord' },
  { href: 'https://x.com/AppObserverAI', label: 'X (Twitter)' },
  { href: 'https://www.youtube.com/@Observer-AI', label: 'YouTube' },
  { href: 'https://www.tiktok.com/@observerai', label: 'TikTok' },
  { href: 'https://www.instagram.com/observer_ai.tech/', label: 'Instagram' },
];

const H2 = 'text-3xl md:text-[2.75rem] font-medium tracking-[-0.035em] leading-[1.1] text-balance';

const LandingPage = () => {
  return (
    <div className="min-h-screen bg-white text-neutral-900 font-golos overflow-x-hidden">
      <nav className="px-6 md:px-8 py-6 flex justify-between items-center">
        <a href="/" className="flex items-center gap-2.5 text-lg font-medium tracking-[-0.02em]">
          <img src="/eye-logo-black.svg" alt="" className="w-7 h-7" />
          Observer
        </a>
        <div className="flex items-center gap-6 md:gap-8">
          <a href="#use-cases" className="hidden md:inline hover:text-neutral-500 transition-colors">Use cases</a>
          <a href="#how-it-works" className="hidden md:inline hover:text-neutral-500 transition-colors">How it works</a>
          <a href="https://discord.gg/wnBb7ZQDUC" className="hidden md:inline hover:text-neutral-500 transition-colors">Community</a>
          <GithubStars />
          <a href="#downloads" className="rounded-full bg-neutral-900 px-4 py-2 text-white hover:bg-neutral-700 transition-colors">Download</a>
        </div>
      </nav>

      <header>
        <ObserverLanding />
      </header>

      {/* Use-case showcase, generated from the MCP e2e suite */}
      <UseCaseShowcase />

      {/* Closing line for the showcase */}
      <section id="how-it-works" className="py-20 md:py-32">
        <div className="mx-auto px-6 max-w-5xl">
          <h2 className={H2}>All using local AI, built in</h2>
          <div className="mt-12 md:mt-16 grid md:grid-cols-2 gap-14 md:gap-20">
            {ENGINES.map(c => (
              <div key={c.title} className="flex flex-col">
                <div className="h-9 flex items-center mb-6"><img src={c.logo} alt={c.alt} className={c.h} /></div>
                <h3 className="text-xl font-medium tracking-[-0.02em]">{c.title}</h3>
                <p className="mt-2 mb-8 text-lg text-neutral-500 leading-relaxed">{c.text}</p>
                <dl className="mb-8 space-y-3">
                  {c.facts.map(([k, v]) => (
                    <div key={k} className="grid grid-cols-[7rem_1fr] gap-4">
                      <dt className="text-neutral-500">{k}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
                <a href={c.href} className="group mt-auto inline-flex items-center gap-1.5 self-start font-medium hover:text-neutral-500 transition-colors">
                  {c.cta}<ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                </a>
              </div>
            ))}
          </div>
        </div>
      </section>

      <DownloadsSection />

      <section className="py-20 md:py-32">
        <div className="mx-auto px-6 text-center">
          <h2 className={H2}>Open source. Community driven.</h2>
          <p className="mt-4 mb-10 text-lg text-neutral-500 max-w-lg mx-auto text-balance">
            Observer is built in the open. Create agents, contribute code,
            or just come hang out.
          </p>
          <div className="flex flex-wrap justify-center gap-3">
            <a href="https://app.observer-ai.com" className="rounded-full bg-neutral-900 px-6 py-3 text-white hover:bg-neutral-700 transition-colors">
              Start building
            </a>
            <a href="https://github.com/Roy3838/Observer" className="inline-flex items-center gap-2 rounded-full border border-neutral-300 px-6 py-3 hover:border-neutral-900 transition-colors">
              <Github className="w-4 h-4" />Star on GitHub
            </a>
          </div>
        </div>
      </section>

      <EnterpriseSection />

      <footer className="px-6 md:px-8 py-8 flex flex-col md:flex-row md:justify-between gap-x-10 gap-y-4 text-sm text-neutral-500">
        <span className="shrink-0">© {new Date().getFullYear()} Observer AI. Open source under AGPL-3.0.</span>
        <div className="flex flex-wrap md:justify-end gap-x-6 gap-y-2">
          {FOOTER_LINKS.map(({ href, label }) => (
            <a key={label} href={href} target="_blank" rel="noopener noreferrer" className="hover:text-neutral-900 transition-colors">{label}</a>
          ))}
          <a href="#how-it-works" className="hover:text-neutral-900 transition-colors">How it works</a>
          <Link to="/privacy" className="hover:text-neutral-900 transition-colors">Privacy</Link>
          <Link to="/terms" className="hover:text-neutral-900 transition-colors">Terms</Link>
          <a href="mailto:help@observer-ai.com" className="hover:text-neutral-900 transition-colors">help@observer-ai.com</a>
        </div>
      </footer>
    </div>
  );
};

export default LandingPage;
