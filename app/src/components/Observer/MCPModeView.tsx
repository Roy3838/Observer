// src/components/Observer/MCPModeView.tsx
//
// What the Observer tab shows while the MCP switch is on: an outside client (Claude Code, ...)
// drives Observer, so there is no chat, only the live card of every running agent. App's running
// set decides which cards show, so one goes away as soon as its agent stops or is deleted
// (wait_for deletes its agent when it fires).

import React, { useEffect, useState } from 'react';
import type { CompleteAgent } from '@utils/agent_database';
import { StreamManager, type StreamState } from '@utils/streamManager';
import { setMcpOn } from '../../mcp/mcpSwitch';
import { McpConnect } from '../McpConnect';
import RunInBackgroundButton from '../RunInBackgroundButton';
import AgentLiveCard from './AgentLiveCard';

const noop = () => {};

const TurnOffButton: React.FC = () => (
  <button
    type="button"
    onClick={() => setMcpOn(false)}
    className="flex-shrink-0 px-4 py-2 rounded-full border border-gray-300 bg-white text-sm font-medium text-gray-700 hover:bg-gray-100 transition-colors"
  >
    Turn off MCP
  </button>
);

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
            “When my dog is out of food, go on amazon and order more”
          </p>
          <div className="mt-8 w-full text-left">
            <p className="mb-1.5 text-xs text-gray-500">Connect your agent</p>
            <McpConnect compact />
          </div>
          <div className="mt-8 flex flex-wrap items-start justify-center gap-2">
            <RunInBackgroundButton />
            <TurnOffButton />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex-1 min-h-0 overflow-y-auto px-2 md:px-4 pb-8">
      <div className={`mx-auto w-full md:pt-6 ${live.length === 1 ? 'max-w-2xl' : 'max-w-4xl'}`}>
        {/* On mobile, the title clears the fixed menu button (AppHeader). */}
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-4 mb-6">
          <div className="max-md:pl-12">
            <h1 className="text-2xl md:text-3xl font-semibold text-gray-800">MCP Mode</h1>
            <p className="mt-1 text-sm text-gray-500">
              Your agent is driving Observer. {live.length === 1 ? '1 agent is' : `${live.length} agents are`} watching.
            </p>
          </div>
          <div className="flex flex-wrap items-start gap-2">
            <RunInBackgroundButton />
            <TurnOffButton />
          </div>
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
              showBackgroundButton={false}
            />
          ))}
        </div>
      </div>
    </div>
  );
};

export default MCPModeView;
