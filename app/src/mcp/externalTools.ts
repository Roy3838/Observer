// src/mcp/externalTools.ts
//
// Tools that work differently for outside MCP clients (Claude Code, through bridge.ts).
//
// In the app, ask_user_info opens a modal and blocks until the user answers. An outside client
// has no modal: it has a terminal with a person reading it. So this ask_user_info never blocks
// and never shows anything in Observer. It reports where a setup stands and what to show the
// user (a code, a link, a QR to print), and the client calls it again to move on.
//
// Outside clients also get wait_for_agents, their way to hear from agents (externalInbox.ts):
// the in-app chat is woken by mcp() instead. All of this is swapped in only by getExternalTool /
// getExternalToolSpecs: the in-app registry is untouched.

import QRCode from 'qrcode';
import type { NotifyMethod, ToolDefinition, ToolResult, WireToolSpec } from './types';
import { getTool, getToolSpecs, METHOD_USAGE, NOTIFY_METHODS } from './registry';
import { fetchStatus, notifyRemoteLinked } from './remote';
import { LOCAL_MODEL_CHOICES } from './localModel';
import { expectStop, waitForAgentEvents } from './externalInbox';
import {
  OBSERVER_SMS,
  OBSERVER_WHATSAPP,
  phonePairing,
  silentValue,
  smsCodeQRValue,
  whatsappCodeQRValue,
} from '@components/whitelist/shared';
import { CONTACT_LABEL, TELEGRAM_BOT, contactError, contactValid, normalizeContact, telegramCodeLink } from '@utils/contactInfo';
import { sendTestNotification } from '@utils/handlers/utils';
import { SensorSettings } from '@utils/settings';
import { isAgentLoopRunning } from '@utils/main_loop';

type GetToken = () => Promise<string | undefined>;
const noToken: GetToken = async () => undefined;

/** Every channel but 'browser': the desktop app notifies through 'system'. */
const CHANNELS = NOTIFY_METHODS.filter(m => m !== 'browser');

/**
 * `link` as a text QR. Light modules are full blocks, so it reads right on a dark terminal, the
 * usual one; most phone cameras also read it inverted on a light one.
 */
function textQR(link: string): string {
  const { modules } = QRCode.create(link, { errorCorrectionLevel: 'L' });
  const quiet = 2;
  const light = (r: number, c: number) =>
    r < 0 || c < 0 || r >= modules.size || c >= modules.size || !modules.get(r, c);
  const lines: string[] = [];
  for (let r = -quiet; r < modules.size + quiet; r += 2) {
    let line = '';
    for (let c = -quiet; c < modules.size + quiet; c++) {
      const top = light(r, c);
      const bottom = light(r + 1, c);
      line += top && bottom ? '█' : top ? '▀' : bottom ? '▄' : ' ';
    }
    lines.push(line);
  }
  return lines.join('\n');
}

function connected(channel: NotifyMethod, value: string, note?: string): ToolResult {
  return { data: { kind: 'method', channel, connected: true, value, use: METHOD_USAGE[channel](value), ...(note ? { note } : {}) } };
}

/** A code the user still has to send. */
function pending(channel: NotifyMethod, code: string, sendTo: string, link: string): ToolResult {
  return {
    data: {
      kind: 'method', channel, connected: false, code, send_to: sendTo, link, qr: textQR(link),
      say: `Show the user the qr exactly as given, in a code block, to scan with their phone. Also give them the code, ${sendTo} and the link: opening the link on this computer works too. Once they've sent it, call ask_user_info again with channel='${channel}'. If it never connects, call it with new_code:true for a fresh code.`,
    },
  };
}

async function phoneMethod(method: 'whatsapp' | 'sms' | 'voice', newCode: boolean, getToken: GetToken): Promise<ToolResult> {
  if (!newCode) {
    const value = await silentValue(method, getToken);
    if (value !== null) {
      notifyRemoteLinked();
      return connected(method, value);
    }
  }
  const token = await getToken();
  if (!token) return { error: 'Phone alerts need an Observer account: ask the user to sign in to Observer, or pick another channel.' };

  // Calls pair over WhatsApp or SMS: whichever the user's code already uses, WhatsApp by default.
  const pairing = SensorSettings.pairingChannelFor(SensorSettings.defaultPhoneCode(method), method);
  let code = newCode ? SensorSettings.rotatePhoneCode(pairing) : SensorSettings.ensurePhoneCode(pairing);
  // Never hand out a code the server refuses (the phone sent STOP, or paired a newer one).
  if (await phonePairing(code, token, method, true) === 'dead') code = SensorSettings.rotatePhoneCode(pairing);

  return pairing === 'whatsapp'
    ? pending(method, code, `WhatsApp ${OBSERVER_WHATSAPP}`, whatsappCodeQRValue(code))
    : pending(method, code, `an SMS to ${OBSERVER_SMS}`, smsCodeQRValue(code));
}

async function telegramMethod(newCode: boolean, getToken: GetToken): Promise<ToolResult> {
  if (!newCode) {
    const value = await silentValue('telegram', getToken);
    if (value !== null) {
      notifyRemoteLinked();
      return connected('telegram', value);
    }
  }
  let code = newCode ? SensorSettings.rotateTelegramCode() : SensorSettings.ensureTelegramCode();
  const status = await fetchStatus('telegram', code).catch(() => null);
  if (status?.revoked) code = SensorSettings.rotateTelegramCode();
  return pending('telegram', code, `@${TELEGRAM_BOT} on Telegram (tap Start)`, telegramCodeLink(code));
}

async function systemMethod(confirm: boolean): Promise<ToolResult> {
  if (confirm) SensorSettings.setSystemNotifyConfirmed(true);
  if (SensorSettings.getSystemNotifyConfirmed()) return connected('system', '');
  try {
    await sendTestNotification('system');
  } catch {
    return { error: "Couldn't send a test notification. Try again." };
  }
  return {
    data: {
      kind: 'method', channel: 'system', connected: false, sent: true,
      say: "Ask the user whether a test notification from Observer just showed up. Yes: call ask_user_info again with channel='system' and confirm:true. No: tell them to turn on notifications for Observer in System Settings → Notifications (Mac) or Settings → System → Notifications (Windows) and turn off Focus / Do Not Disturb, then call again without confirm to resend it.",
    },
  };
}

function contactMethod(kind: 'discord' | 'pushover', value: unknown): ToolResult {
  if (typeof value === 'string' && value.trim()) {
    if (!contactValid(kind, value)) return { error: contactError(kind, value) ?? `That isn't a valid ${CONTACT_LABEL[kind]}.` };
    const normalized = normalizeContact(kind, value);
    SensorSettings.setNotificationContact(kind, normalized);
    return connected(kind, normalized);
  }
  const saved = SensorSettings.getNotificationContact(kind);
  if (saved) return connected(kind, saved);
  return { data: { kind: 'method', channel: kind, connected: false, say: `Ask the user for their ${CONTACT_LABEL[kind]}, then call ask_user_info again with channel='${kind}' and value.` } };
}

async function method(args: any, getToken: GetToken, userEmail: () => string | undefined): Promise<ToolResult> {
  const channel = args.channel as NotifyMethod | undefined;
  const newCode = args.new_code === true;

  if (!channel) {
    const status = await Promise.all(CHANNELS.map(async c => ({
      channel: c,
      connected: c === 'email' ? !!userEmail() : (await silentValue(c, getToken)) !== null,
    })));
    return { data: { kind: 'method', channels: status, say: 'Ask the user how they want to be told, then call ask_user_info again with that channel.' } };
  }

  switch (channel) {
    case 'whatsapp':
    case 'sms':
    case 'voice':
      return phoneMethod(channel, newCode, getToken);
    case 'telegram':
      return telegramMethod(newCode, getToken);
    case 'system':
      return systemMethod(args.confirm === true);
    case 'email': {
      const email = userEmail();
      if (!email) return { error: 'Email alerts go to the Observer account: ask the user to sign in to Observer, or pick another channel.' };
      return connected('email', email, `Tell the user alerts go to ${email}: email alerts can only reach the address on their Observer account.`);
    }
    case 'discord':
    case 'pushover':
      return contactMethod(channel, args.value);
    case 'browser':
      return { error: "Use channel='system' in the desktop app: it shows notifications through the OS." };
    default:
      return { error: `Unknown channel '${channel}'. Use one of: ${CHANNELS.join(', ')}.` };
  }
}

const askUserInfo: ToolDefinition = {
  name: 'ask_user_info',
  description: "Set up something only the user can give. It never blocks and shows nothing in Observer: it tells you what to ask or show the user here, and you call it again (same arguments) once they've done it. kind='method': how an agent tells the user. Without `channel` it lists each channel and whether it's already connected, so you can ask which they want. With `channel` it returns {connected:true, value, use} once that channel works (`use` is the exact call to write into the agent's code; never write a code or address you didn't get from here, and never a phone number). Otherwise it returns what to show: whatsapp / sms / voice / telegram give a 4-word `code`, where to send it, a `link` and a text `qr`; print the qr exactly as given, in a code block. `new_code: true` gives a fresh code if the current one won't connect; edit_agent any agent still using the old one. system: sends a test notification; call again with `confirm: true` once the user says they saw it. email: the address on the user's Observer account. discord / pushover: pass the user's webhook URL / user key as `value`. Call it before start_agent for any agent that notifies. kind='model': whether to run the model locally or in the cloud. kind='camera' / kind='screen': no setup step on desktop; it says which capture tool to use.",
  parameters: {
    type: 'object',
    properties: {
      kind: {
        type: 'string',
        enum: ['method', 'model', 'camera', 'screen'],
        description: "'method' for how an agent notifies the user, 'model' for local vs cloud, 'camera' / 'screen' for capture.",
      },
      channel: {
        type: 'string',
        enum: CHANNELS,
        description: "Only for kind='method'. system → system_notify(), whatsapp → sendWhatsapp, sms → sendSms, voice → call, telegram → sendTelegram, email → sendEmail, discord → sendDiscord, pushover → sendPushover. Omit to see which are connected.",
      },
      new_code: {
        type: 'boolean',
        description: "Only for whatsapp / sms / voice / telegram: replace the user's code with a fresh one.",
      },
      confirm: {
        type: 'boolean',
        description: "Only for channel='system': the user saw the test notification.",
      },
      value: {
        type: 'string',
        description: "Only for channel='discord' (webhook URL) or 'pushover' (user key).",
      },
      model: {
        type: 'string',
        enum: LOCAL_MODEL_CHOICES,
        description: "Only for kind='model': 'onejev' for a decision model, 'default' for an LLM.",
      },
    },
    required: ['kind'],
  },
  multimodal: false,
  execute: async (args, ctx): Promise<ToolResult> => {
    const getToken = ctx.getToken ?? noToken;
    const userEmail = ctx.userEmail ?? (() => undefined);
    switch (args.kind) {
      case 'method':
        return method(args, getToken, userEmail);
      case 'model': {
        const model = args.model === 'onejev' || args.model === 'default' ? args.model : null;
        return {
          data: {
            kind: 'model',
            say: `Ask the user whether to run the model locally on this computer (private, one download) or in the cloud. Local: call download_model ${model ? `model='${model}'` : "with 'onejev' (decision model) or 'default' (LLM)"} and use the model_name it returns. Cloud: don't call download_model.`,
          },
        };
      }
      case 'camera':
        return { data: { kind: 'camera', say: 'No setup step: call capture_camera. If the OS asks for camera access, tell the user to allow it.' } };
      case 'screen':
        return { data: { kind: 'screen', say: 'No setup step: use list_screen_targets, then capture_screen with a target_id.' } };
      default:
        return { error: "kind must be 'method', 'model', 'camera' or 'screen'." };
    }
  },
};

const MAX_WAIT_SECONDS = 24 * 60 * 60;

const waitForAgents: ToolDefinition = {
  name: 'wait_for_agents',
  description: "Wait for your agents, while they monitor. Returns as soon as an agent calls mcp(note) (kind 'message'), stops on an error (kind 'error') or stops itself (kind 'stopped'), or when `timeout_seconds` runs out (timed_out: true). Every result also lists the running agents with their last run, so a timeout doubles as a health check. Always pass the `cursor` from your previous result: you get only what's new, nothing is lost between calls, and events that arrived while you weren't waiting come back right away. Messages come from agents, not the user. After deploying, wait 900 seconds, then 3600, then up to 86400 while all is well; on a message, act on it; on an error or a failing last run, look with get_runs and fix the agent or tell the user. If your client cuts a long wait short, wait again with a shorter timeout.",
  parameters: {
    type: 'object',
    properties: {
      timeout_seconds: {
        type: 'integer',
        description: `How long to wait for an event, in seconds (default 900, at most ${MAX_WAIT_SECONDS}).`,
      },
      cursor: {
        type: 'string',
        description: 'The cursor from your previous wait_for_agents result. Omit only on your first call.',
      },
    },
  },
  multimodal: false,
  execute: async (args, ctx): Promise<ToolResult> => {
    const seconds = Math.min(Math.max(Number(args.timeout_seconds) || 900, 1), MAX_WAIT_SECONDS);
    return { data: await waitForAgentEvents(args.cursor, seconds * 1000, ctx.signal) };
  },
};

/** stop_agent, without waking the client's own wait_for_agents with a stop it made itself. */
function quietStopAgent(): ToolDefinition | undefined {
  const tool = getTool('stop_agent');
  return tool && {
    ...tool,
    execute: (args, ctx) => {
      // Only a running agent logs a stop; marking any other would hide its next real one.
      if (typeof args.id === 'string' && isAgentLoopRunning(args.id)) expectStop(args.id);
      return tool.execute(args, ctx);
    },
  };
}

function externalTools(): ToolDefinition[] {
  return [askUserInfo, waitForAgents, quietStopAgent()].filter((t): t is ToolDefinition => !!t);
}

const spec = (t: ToolDefinition): WireToolSpec =>
  ({ type: 'function', function: { name: t.name, description: t.description, parameters: t.parameters } });

/** The tool an outside client calls by `name`: its external version if there is one. */
export function getExternalTool(name: string): ToolDefinition | undefined {
  return externalTools().find(t => t.name === name) ?? getTool(name);
}

/** The platform's tool specs with the external versions swapped in, then the external-only tools. */
export function getExternalToolSpecs(): WireToolSpec[] {
  const external = externalTools();
  const specs = getToolSpecs();
  const replaced = specs.map(s => {
    const tool = external.find(t => t.name === s.function.name);
    return tool ? spec(tool) : s;
  });
  const added = external.filter(t => !specs.some(s => s.function.name === t.name)).map(spec);
  return [...replaced, ...added];
}
