// The hero's two commands: install Observer, then add it to the visitor's harness. The second one
// rolls through the harnesses until the visitor picks theirs.

import { useEffect, useState } from 'react';
import { Check, Copy } from 'lucide-react';

// Each one checked against the harness's own CLI or docs (Dec 2026). OpenClaw has no `--` form.
const ADD = 'mcp add observer -- observe mcp';
const HARNESSES = [
  { name: 'Claude Code', bin: 'claude', args: ADD },
  { name: 'Codex', bin: 'codex', args: ADD },
  { name: 'Copilot', bin: 'copilot', args: ADD },
  { name: 'OpenCode', bin: 'opencode', args: ADD },
  { name: 'OpenClaw', bin: 'openclaw', args: 'mcp add observer --command observe --arg mcp' },
  { name: 'Hermes', bin: 'hermes', args: ADD },
  { name: 'Antigravity', bin: 'agy', args: ADD },
];
const CYCLE_MS = 2400;

const SYSTEMS = [
  { name: 'macOS & Linux', install: 'curl -fsSL https://observer-ai.com/install.sh | sh' },
  { name: 'Windows', install: 'irm https://observer-ai.com/install.ps1 | iex' },
];

const CopyButton = ({ text }: { text: string }) => {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch { /* clipboard blocked: the command can still be selected */ }
  };
  return (
    <button onClick={copy} aria-label={`Copy: ${text}`} className="shrink-0 p-2 rounded-md text-neutral-400 hover:text-neutral-900 hover:bg-neutral-200 transition-colors">
      {copied ? <Check className="w-4 h-4 text-neutral-900" /> : <Copy className="w-4 h-4" />}
    </button>
  );
};

/** The harness's command name: the current one rolls in from below as the last one leaves above.
 *  The text is monospace, so its width is its length in `ch`. */
const RollingBin = ({ index }: { index: number }) => (
  <span
    className="relative inline-block h-[1.5em] overflow-hidden align-bottom transition-[width] duration-500 ease-out motion-reduce:transition-none"
    style={{ width: `${HARNESSES[index].bin.length}ch` }}
  >
    {HARNESSES.map((h, i) => (
      <span
        key={h.bin}
        aria-hidden={i !== index}
        className="absolute left-0 top-0 font-semibold leading-[1.5] transition-[transform,opacity] duration-500 ease-out motion-reduce:transition-none"
        style={{
          transform: `translateY(${i === index ? 0 : i === (index + HARNESSES.length - 1) % HARNESSES.length ? -100 : 100}%)`,
          opacity: i === index ? 1 : 0,
        }}
      >
        {h.bin}
      </span>
    ))}
  </span>
);

/** A row of names, the chosen one in black. */
const Choice = ({ label, names, index, onPick, className }: { label: string; names: string[]; index: number; onPick: (i: number) => void; className: string }) => (
  <div role="group" aria-label={label} className={`flex flex-wrap justify-center gap-x-1 text-sm ${className}`}>
    {names.map((name, i) => (
      <button
        key={name}
        aria-pressed={i === index}
        onClick={() => onPick(i)}
        className={`px-2 py-1.5 transition-colors duration-300 ${i === index ? 'text-neutral-900' : 'text-neutral-400 hover:text-neutral-900'}`}
      >
        {name}
      </button>
    ))}
  </div>
);

const ROW = 'flex items-center gap-2 sm:gap-3 pl-4 sm:pl-5 pr-2 sm:pr-2.5 py-1.5';
const COMMAND = 'flex-1 min-w-0 overflow-x-auto whitespace-nowrap leading-[1.5] [scrollbar-width:none]';

const HeroInstall = () => {
  const [system, setSystem] = useState(() => (/Windows/.test(navigator.userAgent) ? 1 : 0));
  const [index, setIndex] = useState(0);
  const [picked, setPicked] = useState(false);
  const [hover, setHover] = useState(false);
  const { install } = SYSTEMS[system];
  const { bin, args } = HARNESSES[index];

  // Holds still under the pointer, so what's copied is what was on screen.
  useEffect(() => {
    if (picked || hover || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const t = window.setTimeout(() => setIndex(i => (i + 1) % HARNESSES.length), CYCLE_MS);
    return () => window.clearTimeout(t);
  }, [index, picked, hover]);

  return (
    <div className="w-full max-w-2xl">
      <Choice label="Your system" names={SYSTEMS.map(s => s.name)} index={system} onPick={setSystem} className="mb-2" />
      <div
        onPointerEnter={() => setHover(true)}
        onPointerLeave={() => setHover(false)}
        onFocus={() => setPicked(true)}
      >
        <div className="rounded-2xl bg-neutral-100 py-1.5 font-mono text-[11px] sm:text-sm text-left">
          <div className={ROW}>
            <code className={COMMAND}>{install}</code>
            <CopyButton text={install} />
          </div>
          <div className={ROW}>
            <code className={COMMAND}><RollingBin index={index} /> {args}</code>
            <CopyButton text={`${bin} ${args}`} />
          </div>
        </div>
        <Choice label="Your harness" names={HARNESSES.map(h => h.name)} index={index} onPick={i => { setIndex(i); setPicked(true); }} className="mt-2" />
      </div>
    </div>
  );
};

export default HeroInstall;
