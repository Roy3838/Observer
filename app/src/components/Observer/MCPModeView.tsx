// src/components/Observer/MCPModeView.tsx
//
// What the Observer tab shows while the MCP switch is on: an outside client (Claude Code, ...)
// drives Observer, so there is no chat, only the live card of every running agent. App's running
// set decides which cards show, so one goes away as soon as its agent stops or is deleted
// (wait_for deletes its agent when it fires).

import React, { useEffect, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { invoke } from '@tauri-apps/api/core';
import type { CompleteAgent } from '@utils/agent_database';
import { StreamManager, type StreamState } from '@utils/streamManager';
import { Logger } from '@utils/logging';
import { setMcpOn } from '../../mcp/mcpSwitch';
import AgentLiveCard from './AgentLiveCard';

const noop = () => {};

const TurnOffButton: React.FC = () => (
  <button
    type="button"
    onClick={() => setMcpOn(false)}
    className="flex-shrink-0 px-4 py-2 rounded-lg border border-gray-300 bg-white text-sm font-medium text-gray-700 hover:bg-gray-100 transition-colors"
  >
    Turn off MCP
  </button>
);

/** The command that connects Claude Code: the one that opens Observer when needed, where there is one. */
const ConnectCommand: React.FC = () => {
  const [command, setCommand] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    invoke<{ launch: string | null; http: string }>('get_mcp_connect_command')
      .then(({ launch, http }) => setCommand(launch ?? http))
      .catch(error => Logger.error('MCP', `Couldn't load the connect command: ${error instanceof Error ? error.message : String(error)}`));
  }, []);

  useEffect(() => {
    if (!copied) return;
    const id = setTimeout(() => setCopied(false), 2000);
    return () => clearTimeout(id);
  }, [copied]);

  const copy = async () => {
    if (!command) return;
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
    } catch (error) {
      Logger.error('MCP', `Couldn't copy the connect command: ${error instanceof Error ? error.message : String(error)}`);
    }
  };

  if (!command) return null;
  return (
    <div className="mt-8 w-full text-left">
      <p className="mb-1.5 text-xs text-gray-500">Connect Claude Code</p>
      <div className="flex items-center gap-1 rounded-lg bg-gray-100 pl-3.5 pr-1 py-1">
        <code className="flex-1 min-w-0 truncate select-all font-mono text-xs text-gray-700" title={command}>{command}</code>
        <button
          type="button"
          onClick={copy}
          title={copied ? 'Copied' : 'Copy command'}
          aria-label="Copy MCP connect command"
          className="p-2.5 rounded-lg text-gray-500 hover:text-gray-800 hover:bg-gray-200 transition-colors flex-shrink-0"
        >
          {copied ? <Check className="h-4 w-4 text-green-600" /> : <Copy className="h-4 w-4" />}
        </button>
      </div>
    </div>
  );
};

interface MCPModeViewProps {
  agents: CompleteAgent[];
  runningAgents: Set<string>;
  startingAgents: Set<string>;
  onToggleAgent: (agentId: string, isCurrentlyRunning: boolean) => void;
  onOpenMicroAgents?: () => void;
}

const MCPModeView: React.FC<MCPModeViewProps> = ({ agents, runningAgents, startingAgents, onToggleAgent, onOpenMicroAgents }) => {
  const [streams, setStreams] = useState<StreamState>(StreamManager.getCurrentState());
  useEffect(() => {
    StreamManager.addListener(setStreams);
    return () => StreamManager.removeListener(setStreams);
  }, []);

  const live = agents.filter(a => runningAgents.has(a.id) || startingAgents.has(a.id));

  if (live.length === 0) {
    return (
      <div className="flex-1 min-h-0 overflow-y-auto flex px-4">
        <div className="m-auto w-full max-w-lg py-8 flex flex-col items-center text-center">
          <img src="/eye-logo-black.svg" alt="" className="h-14 w-14" />
          <h1 className="mt-6 text-2xl md:text-3xl font-semibold text-gray-800">MCP Mode</h1>
          <p className="mt-2 text-gray-600">
            No agents are running. Ask your coding agent to wait for something on your screen, and it shows up here.
          </p>
          <p className="mt-6 w-full px-5 py-4 rounded-xl border border-gray-200 bg-white text-sm text-gray-800">
            “Wait for my video export to finish, then upload it.”
          </p>
          <ConnectCommand />
          <div className="mt-8"><TurnOffButton /></div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 min-h-0 overflow-y-auto px-2 md:px-4 pb-8">
      <div className={`mx-auto w-full md:pt-6 ${live.length === 1 ? 'max-w-2xl' : 'max-w-4xl'}`}>
        {/* On mobile, the title clears the fixed menu button (AppHeader). */}
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 mb-6 max-md:pl-12">
          <div>
            <h1 className="text-2xl md:text-3xl font-semibold text-gray-800">MCP Mode</h1>
            <p className="mt-1 text-sm text-gray-500">
              Your agent is driving Observer. {live.length === 1 ? '1 agent is' : `${live.length} agents are`} watching.
            </p>
          </div>
          <TurnOffButton />
        </div>
        <div className="grid gap-5 items-start grid-cols-[repeat(auto-fill,minmax(min(100%,380px),1fr))]">
          {live.map(agent => (
            <AgentLiveCard
              key={agent.id}
              agent={agent}
              isRunning={runningAgents.has(agent.id)}
              isStarting={startingAgents.has(agent.id)}
              streams={streams}
              onToggle={onToggleAgent}
              onSelectAgent={onOpenMicroAgents}
              pinned={false}
              unfolded={false}
              onUnfold={noop}
            />
          ))}
        </div>
      </div>
    </div>
  );
};

export default MCPModeView;
