// src/mcp/waitFor.ts
//
// The two tools an outside client needs for one simple watch job, without the full tool set:
//
//   screen()                                   the main display, from the capture pipeline agents use
//   wait_for(question, box_2d?, timeout_seconds?)
//
// wait_for builds the smallest agent there is: one yes/no question about the main display (or a
// box of it), asked of a decision model every 10 seconds. The answer it gets right now is the
// baseline; the agent wakes the client when the answer leaves it. The client's model sees nothing
// while it waits, and one cropped frame when the agent fires.
//
// Everything goes through the regular tools (capture_screen, set_screen_crop, create_agent,
// start_agent, ...), so the agent passes the same ontology checks as one a model writes itself.
// cli/src/mcp.rs shows these two tools (plus open_observer) until the client asks for the rest;
// keep their descriptions in step with the ones there.
//
// The decision model is the one `observe setup` chose (cli/src/setup.rs): OneJev on this
// computer, or clef-flash in the cloud (which needs the sign-in). wait_for never starts the
// 1.3 GB download itself; setup does, and wait_for says so while it runs.

import type { ToolContext, ToolDefinition, ToolResult } from './types';
import { callTool } from './core';
import { waitForAgentEvents, expectStop } from './externalInbox';
import { noulTrigger } from './ontology/derive';
import { getAgent } from '@utils/agent_database';
import { isAgentLoopRunning } from '@utils/main_loop';
import { IterationStore } from '@utils/IterationStore';
import { ModelManager } from '@utils/ModelManager';
import { preProcess } from '@utils/pre-processor';
import { tauriStreamCapture } from '@utils/tauriStreamCapture';
import { imageDataUrl } from '@utils/imageDataUrl';
import { isDesktop } from '@utils/platform';
import { setupStatus, formatBytes, type SetupStatus } from '@utils/observeCli';
import { downloadLocalModel } from './localModel';

const CLOUD_MODEL = 'clef-flash';
const LOOP_SECONDS = 10;
const DEFAULT_WAIT_SECONDS = 900;
const MAX_WAIT_SECONDS = 24 * 60 * 60;
const BOX_HELP = 'box_2d is [ymin, xmin, ymax, xmax], normalized 0–1000, read off the frame screen() returned.';
const DESKTOP_ONLY = 'screen and wait_for need the Observer desktop app. Call open_observer and use the full tools.';

/** The main display's target id: the primary monitor, or the first one. */
async function mainDisplay(): Promise<{ id: string; name: string } | null> {
  const monitors = (await tauriStreamCapture.getTargets(false)).filter(t => t.kind === 'monitor');
  const main = monitors.find(t => t.isPrimary) ?? monitors[0];
  return main ? { id: main.id, name: main.name } : null;
}

/** Start (or reuse) the screen stream on the main display and return capture_screen's result. */
async function captureMainDisplay(ctx: ToolContext): Promise<ToolResult> {
  const display = await mainDisplay();
  if (!display) return { error: 'No display found to capture.' };
  return callTool('capture_screen', { target_id: display.id }, ctx);
}

/** Same question and box → same agent, so calling wait_for again picks the watch back up. */
function agentIdFor(question: string, box: number[] | undefined): string {
  const slug = question.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 24);
  let hash = 5381;
  for (const ch of JSON.stringify([question, box ?? null])) hash = ((hash * 33) ^ ch.charCodeAt(0)) >>> 0;
  return `wait_${slug}_${hash.toString(36)}`;
}

/** The frame the agent's model saw on its latest iteration (already cropped). */
async function lastFrame(agentId: string): Promise<string[]> {
  const runs = IterationStore.getIterationsForAgent(agentId);
  const last = runs[runs.length - 1] ?? (await IterationStore.getRuns(agentId, { limit: 1 }))[0];
  // getIteration adds the images the model got; the sensor entries only describe them.
  const it = last && (await IterationStore.getIteration(last.id));
  const b64 = it?.modelImages?.[0];
  return b64 ? [imageDataUrl(b64)] : [];
}

/** When each watch was armed, for how long it waited. Only this page's watches. */
const armedAt = new Map<string, number>();

/** Stop and delete a watch agent, and forget its crop. */
async function discard(agentId: string, ctx: ToolContext): Promise<void> {
  if (isAgentLoopRunning(agentId)) await callTool('stop_agent', { id: agentId }, ctx);
  await callTool('delete_agent', { id: agentId }, ctx);
  await callTool('set_screen_crop', { agent_id: agentId, clear: true }, ctx);
}

/** The agent fired: hand back its note and last frame, and clean it up. */
async function fired(agentId: string, note: string, ctx: ToolContext): Promise<ToolResult> {
  // Its code stops it right after mcp(): that stop is no news to the client.
  if (isAgentLoopRunning(agentId)) expectStop(agentId);
  const images = await lastFrame(agentId);
  const since = armedAt.get(agentId);
  armedAt.delete(agentId);
  await discard(agentId, ctx);
  return { data: { fired: true, note, ...(since ? { waited_seconds: Math.round((Date.now() - since) / 1000) } : {}) }, images };
}

/**
 * Ask the decision model the question once, on the frame the agent would get. Returns P(yes) and
 * that frame. The crop is already set on `agentId`, which need not exist yet.
 */
async function baseline(agentId: string, prompt: string, model: string, ctx: ToolContext): Promise<{ noul: number; frame: string } | { error: string }> {
  const pre = await preProcess(agentId, prompt);
  const frame = pre.images?.[0];
  if (!frame) return { error: 'No frame from the screen stream yet. Call wait_for again.' };
  const token = await ctx.getToken?.().catch(() => undefined);
  const { decision } = await ModelManager.getInstance().sendPrompt(model, pre, token);
  const noul = (decision as { noul?: unknown } | null | undefined)?.noul;
  if (typeof noul !== 'number') return { error: `${model} gave no yes/no answer. Rephrase the question as one yes/no question.` };
  return { noul, frame: imageDataUrl(frame) };
}

/** What setup_required tells the client: the three setups, to ask the user about. */
function setupRequired(status: SetupStatus): ToolResult {
  return { data: { setup_required: true, reason: status.reason, ...status.setup_required } };
}

/**
 * The decision model to watch with, ready to use: OneJev loaded on this computer, or clef-flash
 * with a sign-in. Anything else is an answer for the client (setup needed, still downloading).
 */
async function decisionModel(ctx: ToolContext): Promise<{ model: string } | { answer: ToolResult }> {
  let status: SetupStatus;
  try {
    status = await setupStatus();
  } catch (err) {
    return { answer: { error: `Couldn't read Observer's setup: ${err}` } };
  }
  if (status.needs_setup) return { answer: setupRequired(status) };

  if (status.decision_model === 'cloud') {
    if (status.login.state === 'pending') {
      return {
        answer: {
          data: {
            signing_in: true,
            sign_in: status.login.url,
            code: status.login.code,
            say: 'Observer is waiting for the user to sign in (the cloud decision model needs it). Show them the link and code, then call wait_for again.',
          },
        },
      };
    }
    const token = await ctx.getToken?.().catch(() => undefined);
    if (!token) {
      // The sign-in expired since setup: same as signed out.
      const again = await setupStatus().catch(() => status);
      return { answer: again.needs_setup ? setupRequired(again) : { error: 'Observer is signed out. Sign in from the Observer app, or run `observe login`.' } };
    }
    return { model: CLOUD_MODEL };
  }

  const { onejev } = status;
  if (!onejev.ready) {
    const progress = onejev.total ? ` (${formatBytes(onejev.bytes)} of ${formatBytes(onejev.total)})` : '';
    return {
      answer: {
        data: {
          downloading: true,
          bytes: onejev.bytes,
          total: onejev.total,
          say: `OneJev, the local decision model, is still downloading${progress}. Call wait_for again in a minute.`,
        },
      },
    };
  }
  try {
    // On disk already: this pairs its vision file and loads it (no download).
    const loaded = await downloadLocalModel('onejev');
    return { model: loaded.model_name };
  } catch (err) {
    return { answer: { error: `Couldn't load OneJev: ${err instanceof Error ? err.message : err}` } };
  }
}

/** Create and start the watch agent; on any failure nothing is left behind. */
async function arm(agentId: string, question: string, box: number[] | undefined, model: string, ctx: ToolContext): Promise<ToolResult & { now?: 'yes' | 'no' }> {
  const captured = await captureMainDisplay(ctx);
  if (captured.error) return captured;

  const prompt = `${question}\n$SCREEN`;
  const crop = box
    ? await callTool('set_screen_crop', { agent_id: agentId, box_2d: box }, ctx)
    : await callTool('set_screen_crop', { agent_id: agentId, clear: true }, ctx);
  if (crop.error) return { error: `${crop.error} ${BOX_HELP}` };

  const base = await baseline(agentId, prompt, model, ctx);
  if ('error' in base) return { error: base.error };
  if (base.noul >= 0.25 && base.noul <= 0.75) {
    await callTool('set_screen_crop', { agent_id: agentId, clear: true }, ctx);
    return {
      data: {
        unclear: true,
        p_yes: Number(base.noul.toFixed(2)),
        say: `The answer isn't clearly yes or no on this frame, so there's no baseline to watch. Ask about something plainly visible here, or move the box onto it. ${BOX_HELP}`,
      },
      images: [base.frame],
    };
  }

  const now = base.noul > 0.75 ? 'yes' : 'no';
  const note = now === 'yes' ? `No longer true: ${question}` : `Now true: ${question}`;
  const created = await callTool('create_agent', {
    id: agentId,
    name: `Wait: ${question.slice(0, 40)}`,
    description: 'Made by wait_for; deleted once it fires.',
    model_name: model,
    loop_interval_seconds: LOOP_SECONDS,
    system_prompt: prompt,
    code: `if (${noulTrigger(now)}) {\n  await mcp(${JSON.stringify(note)});\n  await stopAgent();\n}`,
    classification: {
      role: 'watcher', task: 'decide', sensor: 'screen', target: 'state', shape: 'event',
      cardinality: 'once', question: 'noul', now,
      ...(box ? { scope: 'region' } : { scope: 'anywhere', scope_reason: 'wait_for without box_2d watches the whole main display.' }),
    },
  }, ctx);
  if (created.error) {
    await callTool('set_screen_crop', { agent_id: agentId, clear: true }, ctx);
    return { error: `${created.error} Rephrase the question.` };
  }

  const started = await callTool('start_agent', { id: agentId }, ctx);
  if (started.error) {
    await discard(agentId, ctx);
    return started;
  }
  armedAt.set(agentId, Date.now());
  return { now };
}

const screen: ToolDefinition = {
  name: 'screen',
  description: "Capture the main display through Observer (opening it if needed). Read wait_for's box_2d off this frame: it comes from the same capture pipeline the watch uses, so the coordinates line up.",
  parameters: { type: 'object', properties: {} },
  multimodal: true,
  surfaces: ['external'],
  execute: async (_args, ctx): Promise<ToolResult> => {
    if (!isDesktop()) return { error: DESKTOP_ONLY };
    const result = await captureMainDisplay(ctx);
    if (result.error) return result;
    return { data: { note: `The main display. ${BOX_HELP}` }, images: result.images };
  },
};

const waitFor: ToolDefinition = {
  name: 'wait_for',
  description: "Wait until something on the main display changes, without spending your tokens. Observer asks a small vision decision model `question` about the screen (or the box_2d region of it) every 10 seconds, and returns when the answer changes from what it is now. Ask about something visible now (\"Is the upload progress bar on screen?\", \"Is the build still running?\"). Returns {fired} with the region's last frame; {unclear} with the frame when the answer isn't clearly yes or no right now (fix the question or the box); {timed_out}, when the watch keeps running: call wait_for again with the same question and box_2d to keep waiting; {setup_required} with three setups to offer the user when Observer has no decision model yet; or {downloading} while its local model downloads.",
  parameters: {
    type: 'object',
    properties: {
      question: { type: 'string', description: 'One yes/no question about what is on screen now.' },
      box_2d: {
        type: 'array',
        items: { type: 'number' },
        minItems: 4,
        maxItems: 4,
        description: 'The region to watch, [ymin, xmin, ymax, xmax] normalized 0–1000, read off screen(). Omit to watch the whole display.',
      },
      timeout_seconds: { type: 'integer', description: `How long to wait before returning timed_out (default ${DEFAULT_WAIT_SECONDS}, at most ${MAX_WAIT_SECONDS}).` },
    },
    required: ['question'],
  },
  multimodal: true,
  surfaces: ['external'],
  execute: async (args, ctx): Promise<ToolResult> => {
    if (!isDesktop()) return { error: DESKTOP_ONLY };
    const question = String(args.question ?? '').trim();
    if (!question) return { error: 'question is required: one yes/no question about what is on screen now.' };
    const box: number[] | undefined = args.box_2d;
    const seconds = Math.min(Math.max(Number(args.timeout_seconds) || DEFAULT_WAIT_SECONDS, 1), MAX_WAIT_SECONDS);
    const deadline = Date.now() + seconds * 1000;
    const agentId = agentIdFor(question, box);

    // Everything the inbox holds, and the cursor to wait from: a watch that fired while nobody
    // was waiting is answered from here.
    const inbox = await waitForAgentEvents(undefined, 0, ctx.signal);
    let cursor = inbox.cursor;
    const message = inbox.events.find(e => e.agent_id === agentId && e.kind === 'message');

    const existing = await getAgent(agentId);
    if (existing && message) return fired(agentId, message.text, ctx);
    if (existing && !isAgentLoopRunning(agentId)) await discard(agentId, ctx); // stopped without firing: start over
    if (!existing || !isAgentLoopRunning(agentId)) {
      const chosen = await decisionModel(ctx);
      if ('answer' in chosen) return chosen.answer;
      const armed = await arm(agentId, question, box, chosen.model, ctx);
      if (armed.error || armed.data) return armed;
    }

    while (true) {
      const remaining = deadline - Date.now();
      if (ctx.signal?.aborted) return { error: 'Cancelled. The watch keeps running: call wait_for again with the same arguments.' };
      if (remaining <= 0) {
        return { data: { timed_out: true, say: 'Still watching. Call wait_for again with the same question and box_2d to keep waiting.' } };
      }
      const result = await waitForAgentEvents(cursor, remaining, ctx.signal);
      cursor = result.cursor;
      for (const event of result.events.filter(e => e.agent_id === agentId)) {
        if (event.kind === 'message') return fired(agentId, event.text, ctx);
        // Stopped or failed without firing (the user stopped it, or the model kept failing).
        await discard(agentId, ctx);
        return { error: `The watch ended without firing: ${event.text}` };
      }
    }
  },
};

export const WAIT_TOOLS: ToolDefinition[] = [screen, waitFor];
