// src/mcp/core.ts
//
// The one way to list and call Observer's tools, for every caller: the in-app chat (runner.ts)
// and outside MCP clients (bridge.ts). Callers only differ in how they carry a call and its
// result (OpenAI messages, MCP content); finding the tool, validating its arguments, cancelling
// and turning failures into results happen here.

import type { Surface, ToolContext, ToolDefinition, ToolResult, WireToolSpec } from './types';
import { getPlatformTools } from './registry';
import { EXTERNAL_TOOLS } from './externalTools';
import { validateArgs } from './validate';

/** The tools `surface` gets on this platform. */
export function listTools(surface: Surface): ToolDefinition[] {
  return [...getPlatformTools(), ...EXTERNAL_TOOLS].filter(t => !t.surfaces || t.surfaces.includes(surface));
}

/** listTools as OpenAI function specs (the model request body, and what MCP's tools/list carries). */
export function toolSpecs(surface: Surface): WireToolSpec[] {
  return listTools(surface).map(t => ({
    type: 'function',
    function: { name: t.name, description: t.description, parameters: t.parameters },
  }));
}

export type ToolDoneListener = (name: string, args: Record<string, any>, surface: Surface) => void;
const doneListeners = new Set<ToolDoneListener>();

/** Hear about every tool call that succeeded, from any surface. Returns the unsubscribe. */
export function onToolDone(listener: ToolDoneListener): () => void {
  doneListeners.add(listener);
  return () => { doneListeners.delete(listener); };
}

const CANCELLED: ToolResult = { error: 'Cancelled.' };

/**
 * Call tool `name` with `args` (a model's raw JSON string or a parsed object). Never throws:
 * every failure comes back as `{ error }`.
 *
 * Aborting `ctx.signal` resolves at once, even for a tool that never looks at the signal itself
 * (e.g. capture_screen's browser picker with nobody there to click it). The call is left to
 * settle in the background and its result is discarded.
 */
export async function callTool(name: string, args: unknown, ctx: ToolContext): Promise<ToolResult> {
  const tool = listTools(ctx.surface).find(t => t.name === name);
  if (!tool) return { error: `Unknown tool: ${name}` };
  const validation = validateArgs(tool, args);
  if (!validation.ok) return { error: validation.error ?? 'Invalid arguments' };
  const { signal } = ctx;
  if (signal?.aborted) return CANCELLED;

  const execution = tool.execute(validation.value, ctx).catch((e): ToolResult => ({
    error: e instanceof Error ? e.message : String(e),
  }));
  const result = !signal ? await execution : await new Promise<ToolResult>(resolve => {
    const onAbort = () => resolve(CANCELLED);
    signal.addEventListener('abort', onAbort, { once: true });
    execution.then(r => {
      signal.removeEventListener('abort', onAbort);
      resolve(r);
    });
  });

  if (!result.error) {
    for (const listener of doneListeners) listener(name, validation.value, ctx.surface);
  }
  return result;
}
