// src/components/McpConnect.tsx
//
// The commands that connect an outside agent to Observer, for Settings and MCP Mode's splash.

import React, { useEffect, useState } from 'react';
import { Check, Copy, RefreshCw } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import { Logger } from '@utils/logging';

/** `observe` (desktop): the CLI a harness runs, which starts Observer when needed.
 *  `url` and `token`: Observer's own server, for connecting directly while Observer is open. */
interface McpConnectInfo {
  observe: string | null;
  url: string;
  token: string;
}

const logError = (what: string) => (error: unknown) =>
  Logger.error('MCP', `${what}: ${error instanceof Error ? error.message : String(error)}`);

/** Every mounted McpConnect's reload: a rotated token must reach them all (MCP Mode's splash
 *  stays mounted behind the other tabs). */
const reloads = new Set<() => void>();

function useMcpConnectInfo(): McpConnectInfo | null {
  const [info, setInfo] = useState<McpConnectInfo | null>(null);
  useEffect(() => {
    const load = () => {
      invoke<McpConnectInfo>('get_mcp_connect_info').then(setInfo).catch(logError("Couldn't load the connect command"));
    };
    // Back from another app: a phone may be on another Wi-Fi, with another address.
    const onVisible = () => { if (!document.hidden) load(); };
    load();
    reloads.add(load);
    document.addEventListener('visibilitychange', onVisible);
    return () => {
      reloads.delete(load);
      document.removeEventListener('visibilitychange', onVisible);
    };
  }, []);
  return info;
}

const rotateToken = () => invoke('rotate_mcp_token')
  .then(() => reloads.forEach(load => load()))
  .catch(logError("Couldn't rotate the token"));

/** Something to copy, with what it is when it isn't simply the command to run. */
interface Step {
  label?: string;
  text: string;
}

interface Harness {
  name: string;
  /** Connect through the CLI. */
  launch: (observe: string) => string;
  /** Connect to the server over HTTP. */
  server: (url: string, token: string) => Step[];
}

// Same list as the landing page's (websites/landing/src/HeroInstall.tsx); keep them in step.
// Server commands checked against each harness's docs or source (Dec 2026). They all differ:
// the header is `Name: value` in Claude Code and Antigravity, `Name=value` in OpenCode and
// OpenClaw, and Codex and Hermes take no header at all, they read the token from a variable.
const viaCli = (bin: string) => (observe: string) => `${bin} mcp add observer -- ${observe} mcp`;
const HARNESSES: Harness[] = [
  {
    name: 'Claude Code',
    launch: viaCli('claude'),
    server: (url, token) => [{ text: `claude mcp add --transport http observer ${url} --header "Authorization: Bearer ${token}"` }],
  },
  {
    name: 'Codex',
    launch: viaCli('codex'),
    server: (url, token) => [
      { text: `codex mcp add observer --url ${url} --bearer-token-env-var OBSERVER_MCP_TOKEN` },
      { label: 'Codex reads the token from the OBSERVER_MCP_TOKEN environment variable every time it starts. Set it to:', text: token },
    ],
  },
  {
    name: 'OpenCode',
    launch: viaCli('opencode'),
    server: (url, token) => [{ text: `opencode mcp add observer --url ${url} --header "Authorization=Bearer ${token}"` }],
  },
  {
    name: 'OpenClaw',
    // No `--` form.
    launch: observe => `openclaw mcp add observer --command ${observe} --arg mcp`,
    server: (url, token) => [{ text: `openclaw mcp add observer --url ${url} --transport streamable-http --header "Authorization=Bearer ${token}"` }],
  },
  {
    name: 'Hermes',
    launch: viaCli('hermes'),
    // `mcp add` would ask for the token, but not again once one is saved, even after a rotation.
    server: (url, token) => [
      { label: 'Save the token first:', text: `hermes config set MCP_OBSERVER_API_KEY ${token}` },
      { label: 'Then add Observer:', text: `hermes mcp add observer --url ${url} --auth header` },
    ],
  },
  {
    name: 'Antigravity',
    launch: viaCli('agy'),
    // Its flags go before the name.
    server: (url, token) => [{ text: `agy mcp add --type http -H "Authorization: Bearer ${token}" observer ${url}` }],
  },
];

const iconButtonClass = "p-2 rounded-lg text-gray-400 hover:text-gray-700 dark:hover:text-gray-200 hover:bg-gray-200/70 dark:hover:bg-gray-700 disabled:opacity-40 transition-colors flex-shrink-0";

/** A terminal command to copy; `onRotate` adds a button that replaces the token inside it. */
const McpCommand: React.FC<{ command: string | null; onRotate?: () => void }> = ({ command, onRotate }) => {
  const [copied, setCopied] = useState<string | null>(null);
  useEffect(() => {
    if (!copied) return;
    const id = setTimeout(() => setCopied(null), 2000);
    return () => clearTimeout(id);
  }, [copied]);
  const isCopied = copied !== null && copied === command;

  const copy = async () => {
    if (!command) return;
    try {
      await navigator.clipboard.writeText(command);
      setCopied(command);
    } catch (error) {
      logError("Couldn't copy the connect command")(error);
    }
  };

  return (
    <div className="flex items-center gap-1 min-w-0 rounded-xl border border-gray-200 dark:border-gray-700 bg-gray-50 dark:bg-gray-800/60 pl-3.5 pr-1.5 py-1.5">
      <code className="flex-1 min-w-0 truncate select-all font-mono text-xs text-left text-gray-700 dark:text-gray-300" title={command ?? undefined}>{command ?? '…'}</code>
      {onRotate && (
        <button
          type="button"
          onClick={onRotate}
          disabled={!command}
          title="Rotate token: clients using the old one have to reconnect"
          aria-label="Rotate MCP token"
          className={iconButtonClass}
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      )}
      <button
        type="button"
        onClick={copy}
        disabled={!command}
        title={isCopied ? 'Copied' : 'Copy command'}
        aria-label="Copy MCP connect command"
        className={iconButtonClass}
      >
        {isCopied ? <Check className="h-3.5 w-3.5 text-green-500" /> : <Copy className="h-3.5 w-3.5" />}
      </button>
    </div>
  );
};

const labelClass = "text-xs font-medium text-gray-500 dark:text-gray-400 mb-1.5";

/** Pick a harness, copy its commands: the CLI one where there is a CLI, and the server ones.
 *  `compact` shows only the recommended way, without the button that rotates the token. */
export const McpConnect: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const info = useMcpConnectInfo();
  const [index, setIndex] = useState(0);
  const harness = HARNESSES[index];
  const showServer = !compact || !info?.observe;
  return (
    <div className="space-y-4 text-left">
      <div role="group" aria-label="Your agent" className="flex flex-wrap gap-1 -mx-2">
        {HARNESSES.map((h, i) => (
          <button
            key={h.name}
            type="button"
            aria-pressed={i === index}
            onClick={() => setIndex(i)}
            className={`px-2 py-1 rounded-md text-xs font-medium transition-colors ${
              i === index ? 'bg-gray-200 dark:bg-gray-700 text-gray-900 dark:text-gray-100' : 'text-gray-500 hover:text-gray-900 dark:hover:text-gray-100'
            }`}
          >
            {h.name}
          </button>
        ))}
      </div>
      {info?.observe && (
        <div>
          {!compact && <p className={labelClass}>Opens Observer when needed (recommended)</p>}
          <McpCommand command={harness.launch(info.observe)} />
        </div>
      )}
      {showServer && (
        <div className="space-y-2">
          {info?.observe && <p className={labelClass}>Server: only while Observer is open</p>}
          {info ? harness.server(info.url, info.token).map(({ label, text }) => (
            <div key={text}>
              {label && <p className="text-xs text-gray-500 dark:text-gray-400 mb-1.5">{label}</p>}
              <McpCommand command={text} onRotate={!compact && text.includes(info.token) ? rotateToken : undefined} />
            </div>
          )) : <McpCommand command={null} />}
        </div>
      )}
    </div>
  );
};
