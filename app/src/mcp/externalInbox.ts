// src/mcp/externalInbox.ts
//
// What outside MCP clients wait on (wait_for_agents, externalTools.ts): agents' mcp() messages
// and agents stopping, in one numbered log. Started by MCPProvider in the native apps; an agent's mcp()
// comes here while the MCP switch is on (agentWake.ts).
//
// Clients read the log with a cursor, "everything after this one", and nothing is ever taken
// out of it for a client: a wait the client cut short loses nothing, several sessions each keep
// their own cursor, and what arrives while nobody waits is there for the next wait. Cursors
// carry this page's run id, so one from before Observer restarted reads from the start.

import { Logger, type LogListener } from '@utils/logging';
import { listAgents } from '@utils/agent_database';
import { isAgentLoopRunning } from '@utils/main_loop';
import { IterationStore } from '@utils/IterationStore';
import { setExternalInbox } from './agentWake';

export type AgentEventKind = 'message' | 'error' | 'stopped';

interface AgentEvent {
  id: number;
  at: string;
  kind: AgentEventKind;
  agent_id: string;
  text: string;
}

const MAX_EVENTS = 100;
const RUN = Math.random().toString(36).slice(2, 8);
const events: AgentEvent[] = [];
const waiters = new Set<() => void>();
/** Agents the client stopped itself (stop_agent): their stop isn't news to it. */
const quietStops = new Set<string>();
let nextId = 1;
let started = false;

function push(kind: AgentEventKind, agentId: string, text: string): void {
  events.push({ id: nextId++, at: new Date().toISOString(), kind, agent_id: agentId, text });
  if (events.length > MAX_EVENTS) events.shift();
  for (const wake of [...waiters]) wake();
}

/** Route agents' mcp() here (while MCP is on) and record agents stopping. Called once. */
export function startExternalInbox(): void {
  if (started) return;
  started = true;
  setExternalInbox(wake => push('message', wake.agentId, wake.message));
  // main_loop.ts logs every stop; an error stop logs 'agent-error' first.
  const onLog: LogListener = entry => {
    const logType = entry.details?.logType;
    if (logType === 'agent-error') {
      push('error', entry.source, entry.message);
    } else if (logType === 'agent-status-changed' && entry.details?.content?.status === 'stopped') {
      if (quietStops.delete(entry.source)) return;
      push('stopped', entry.source, entry.message);
    }
  };
  Logger.addListener(onLog);
  // A hot-reloaded copy of this module adds its own listener (dev only).
  import.meta.hot?.dispose(() => Logger.removeListener(onLog));
}

/** The client is about to stop this agent itself: don't wake it with that. */
export function expectStop(agentId: string): void {
  quietStops.add(agentId);
}

function readCursor(cursor: unknown): number {
  if (typeof cursor !== 'string') return 0;
  const [run, id] = cursor.split(':');
  return run === RUN ? Number(id) || 0 : 0;
}

/**
 * Events after `cursor`, waiting up to `timeoutMs` for one if there are none yet. Resolves early,
 * with what's there, if `signal` aborts.
 */
export async function waitForAgentEvents(cursor: unknown, timeoutMs: number, signal?: AbortSignal) {
  const after = readCursor(cursor);
  const pending = () => events.filter(e => e.id > after);

  let timedOut = false;
  if (pending().length === 0 && !signal?.aborted) {
    timedOut = await new Promise<boolean>(resolve => {
      const finish = (expired: boolean) => {
        waiters.delete(onEvent);
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        resolve(expired);
      };
      const onEvent = () => finish(false);
      const onAbort = () => finish(true);
      const timer = setTimeout(() => finish(true), timeoutMs);
      waiters.add(onEvent);
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }

  const found = pending();
  // Same instant as `found`: an event pushed during the await below stays after the cursor.
  const nextCursor = `${RUN}:${nextId - 1}`;
  const agents = await listAgents();
  const names = new Map(agents.map(a => [a.id, a.name]));
  const mentioned = new Set(found.map(e => e.agent_id));

  return {
    events: found.map(e => ({ ...e, agent_name: names.get(e.agent_id) ?? e.agent_id })),
    cursor: nextCursor,
    timed_out: timedOut,
    // Health at a glance: every running agent, and any agent an event is about.
    agents: agents
      .filter(a => isAgentLoopRunning(a.id) || mentioned.has(a.id))
      .map(a => {
        const runs = IterationStore.getIterationsForAgent(a.id);
        const last = runs[runs.length - 1];
        return {
          id: a.id,
          name: a.name,
          running: isAgentLoopRunning(a.id),
          runs_this_session: runs.length,
          ...(last ? { last_run: { at: last.startTime, error: last.hasError } } : {}),
        };
      }),
  };
}
