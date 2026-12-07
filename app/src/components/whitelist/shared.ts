// src/components/whitelist/shared.ts
//
// Single source of truth for the Observer SMS and WhatsApp contacts, the pairing QR payloads,
// and the background polling loop. Shared by the full WhitelistModal and the compact inline
// chip the MCP renders under a `check_whitelist` tool call, so the two surfaces can never
// drift apart.
//
// Phones are reached only through the user's 4-word codes (see api/remote.py), one per
// channel because each pairing is its own opt-in: the SMS code, texted to Observer's number,
// enables SMS and calls; the WhatsApp code, sent to the bot, enables WhatsApp and calls.
// Telegram has its own code, which needs no account: see useTelegramStatus.

import { useEffect, useRef, useState } from 'react';
import type { WhitelistChannel } from '@utils/logging';
import { openExternal } from '@utils/platform';
import { SensorSettings } from '@utils/settings';
import type { PhoneChannel } from '@utils/whitelistCode';
import { fetchStatus, notifyRemoteLinked, type RemoteStatus } from '../../mcp/remote';
import type { NotifyMethod } from '../../mcp/types';
import { browserNotifyReady } from '@utils/handlers/utils';

export const OBSERVER_WHATSAPP = '+1 (555) 783-4727';
export const OBSERVER_WHATSAPP_PLAIN = '15557834727';

/** Opens WhatsApp with the code prefilled: sending it pairs the phone. */
export const whatsappCodeQRValue = (code: string) =>
  `https://wa.me/${OBSERVER_WHATSAPP_PLAIN}?text=${encodeURIComponent(code)}`;

export const openWhatsApp = (code: string) => openExternal(whatsappCodeQRValue(code));

export const OBSERVER_SMS = '+1 (863) 208-5341';
export const OBSERVER_SMS_PLAIN = '+18632085341';

/** Opens the messaging app with the code prefilled: texting it pairs the phone for SMS and calls.
 *  `?&body=` is the form both iOS and Android read. */
export const smsCodeQRValue = (code: string) =>
  `sms:${OBSERVER_SMS_PLAIN}?&body=${encodeURIComponent(code)}`;

export const openSms = (code: string) => openExternal(smsCodeQRValue(code));

/** The disclosure shown wherever the SMS code is: texting it is the user's SMS opt-in. */
export const SMS_CONSENT =
  'By texting this code you agree to receive alert texts and calls from Observer AI. ' +
  'Msg frequency varies. Msg & data rates may apply. Reply HELP for help, DISCONNECT to unlink, STOP to opt out.';

export interface PhoneEntry {
  number: string;
  isWhitelisted: boolean;
}

export type WhitelistPollStatus = 'idle' | 'checking' | 'success';

/** Check a single code against the whitelist API; resolves false on any failure. */
export async function checkNumber(
  number: string,
  token: string,
  channel?: WhitelistChannel,
): Promise<PhoneEntry> {
  try {
    const response = await fetch('https://api.observer-ai.com/tools/is-whitelisted', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${token}`,
      },
      body: JSON.stringify({ phone_number: number, ...(channel ? { channel } : {}) }),
    });
    if (!response.ok) return { number, isWhitelisted: false };
    const data = await response.json();
    return { number, isWhitelisted: data.is_whitelisted };
  } catch (error) {
    console.error(`Error checking whitelist for ${number}:`, error);
    return { number, isWhitelisted: false };
  }
}

/**
 * Polls every number against the whitelist API on a 5s loop until all are whitelisted,
 * then stops. Returns the live statuses plus an aggregate flag the UI flips to green on.
 */
export function useWhitelistPolling(
  initial: PhoneEntry[],
  getToken: () => Promise<string | undefined>,
  channel?: WhitelistChannel,
  enabled = true,
) {
  // Keep the latest getToken without making it an effect dependency (callers often pass a
  // fresh closure each render, which would otherwise restart the interval constantly).
  const getTokenRef = useRef(getToken);
  getTokenRef.current = getToken;

  const key = initial.map(p => p.number).join(',');
  const [numbers, setNumbers] = useState<PhoneEntry[]>(initial);
  const [status, setStatus] = useState<WhitelistPollStatus>('idle');

  useEffect(() => {
    const list = key ? key.split(',') : [];
    if (!enabled || list.length === 0) return;

    let cancelled = false;
    let intervalId = 0;

    const checkAll = async () => {
      setStatus(prev => (prev === 'success' ? prev : 'checking'));
      const token = await getTokenRef.current();
      if (!token) {
        if (!cancelled) setStatus('idle');
        return;
      }
      const checks = await Promise.all(list.map(n => checkNumber(n, token, channel)));
      if (cancelled) return;
      setNumbers(checks);
      if (checks.every(p => p.isWhitelisted)) {
        setStatus('success');
        clearInterval(intervalId);
        notifyRemoteLinked();
      } else {
        setStatus('idle');
      }
    };

    checkAll();
    intervalId = window.setInterval(checkAll, 5000);
    return () => { cancelled = true; clearInterval(intervalId); };
  }, [enabled, channel, key]);

  const allWhitelisted = numbers.length > 0 && numbers.every(p => p.isWhitelisted);
  return { numbers, status, allWhitelisted };
}

/**
 * Where an SMS / WhatsApp code stands for the signed-in account: 'ready' to send to,
 * 'waiting' for the phone to send it (or, on WhatsApp, to reopen Meta's 24h window), or
 * 'dead': the phone disconnected it or paired a newer code (e.g. from another browser), or
 * another account claimed it first. A dead code can never pair again. Null when the server
 * couldn't be reached.
 *
 * The whitelist check alone can't tell 'dead' from 'waiting', so a code that isn't ready is
 * looked up once on /remote/status (revoked, or 403 when it isn't this account's). The check
 * runs first because it claims an unowned code: only after it is a 403 a stranger's.
 */
export type PhonePairing = 'ready' | 'waiting' | 'dead';

export async function phonePairing(code: string, token: string, channel: WhitelistChannel | undefined, lookUp: boolean): Promise<PhonePairing | null> {
  const headers = { 'Content-Type': 'application/json', 'Authorization': `Bearer ${token}` };
  try {
    const check = await fetch('https://api.observer-ai.com/tools/is-whitelisted', {
      method: 'POST',
      headers,
      body: JSON.stringify({ phone_number: code, ...(channel ? { channel } : {}) }),
    });
    if (!check.ok) return null;
    if ((await check.json()).is_whitelisted) return 'ready';
    if (!lookUp) return 'waiting';
    const status = await fetch(`https://api.observer-ai.com/remote/status?code=${encodeURIComponent(code)}`, { headers });
    if (status.status === 403) return 'dead';
    if (!status.ok) return 'waiting';
    return (await status.json()).revoked ? 'dead' : 'waiting';
  } catch {
    return null;
  }
}

/**
 * The SMS or WhatsApp code for `pairing` and where it stands, polled every 5s until ready: the
 * phone counterpart of useTelegramStatus. A dead code is swapped for a fresh one before the QR
 * ever shows it, so the user can't send a code the server will refuse. `state` is 'checking'
 * until the current code's first answer. `create` mints a code on mount (the pairing modal);
 * without it there's none until `setup()` (the settings card). `check` is the channel the
 * whitelist check is for: 'whatsapp' also needs Meta's 24h window open.
 */
export function usePhonePairing(
  pairing: PhoneChannel,
  getToken: () => Promise<string | undefined>,
  opts: { enabled?: boolean; create?: boolean; check?: WhitelistChannel } = {},
) {
  const { enabled = true, create = false, check } = opts;
  const getTokenRef = useRef(getToken);
  getTokenRef.current = getToken;

  const [code, setCode] = useState<string | null>(() =>
    create ? SensorSettings.ensurePhoneCode(pairing) : SensorSettings.getPhoneCode(pairing));
  const [state, setState] = useState<'checking' | PhonePairing>('checking');

  useEffect(() => {
    if (!enabled || !code) return;
    let cancelled = false;
    let intervalId = 0;
    let lookedUp = false;
    setState('checking');

    const poll = async () => {
      const token = await getTokenRef.current();
      if (cancelled) return;
      const next = token ? await phonePairing(code, token, check, !lookedUp) : null;
      if (cancelled) return;
      // Can't tell (offline, signed out): show the code rather than a spinner forever.
      if (next === null) {
        setState(prev => (prev === 'checking' ? 'waiting' : prev));
        return;
      }
      if (next !== 'ready') lookedUp = true;
      if (next === 'dead') {
        clearInterval(intervalId);
        setCode(SensorSettings.rotatePhoneCode(pairing));
        return;
      }
      setState(next);
      if (next === 'ready') {
        clearInterval(intervalId);
        notifyRemoteLinked();
      }
    };

    poll();
    intervalId = window.setInterval(poll, 5000);
    return () => { cancelled = true; clearInterval(intervalId); };
  }, [enabled, code, pairing, check]);

  const setup = () => setCode(SensorSettings.ensurePhoneCode(pairing));
  const rotate = () => setCode(SensorSettings.rotatePhoneCode(pairing));

  return { code, state, ready: state === 'ready', setup, rotate };
}

/**
 * The user's Telegram code and its pairing, polled every 5s until linked. No token: the
 * Telegram code is its own credential. A revoked code (the chat sent /stop, or paired a newer
 * code) is dead for good, so it is swapped for a fresh one and the QR shows that instead.
 */
export function useTelegramStatus(enabled = true) {
  const [code, setCode] = useState(() => SensorSettings.ensureTelegramCode());
  const [status, setStatus] = useState<RemoteStatus | null>(null);

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    let intervalId = 0;

    const check = async () => {
      const next = await fetchStatus('telegram', code);
      if (cancelled) return;
      if (next.revoked) {
        setStatus(null);
        setCode(SensorSettings.rotateTelegramCode());
        return;
      }
      setStatus(next);
      if (next.linked) {
        clearInterval(intervalId);
        notifyRemoteLinked();
      }
    };

    check();
    intervalId = window.setInterval(check, 5000);
    return () => { cancelled = true; clearInterval(intervalId); };
  }, [enabled, code]);

  const rotate = () => {
    setStatus(null);
    setCode(SensorSettings.rotateTelegramCode());
  };

  return { code, status, linked: !!status?.linked, rotate };
}

/**
 * The value for `method` if it already works, without showing anything: a connected phone or
 * Telegram code, a contact the user confirmed before, granted notification permission.
 * null means it needs setting up.
 */
export async function silentValue(method: NotifyMethod, getToken: () => Promise<string | undefined>): Promise<string | null> {
  switch (method) {
    case 'system':
      return SensorSettings.getSystemNotifyConfirmed() ? '' : null;
    case 'browser':
      return browserNotifyReady() ? '' : null;
    case 'whatsapp':
    case 'sms':
    case 'voice': {
      const order: PhoneChannel[] = method === 'sms' ? ['sms'] : method === 'voice' ? ['whatsapp', 'sms'] : ['whatsapp'];
      const codes = order.map(c => SensorSettings.getPhoneCode(c)).filter((c): c is string => !!c);
      if (codes.length === 0) return null;
      const token = await getToken();
      if (!token) return null;
      for (const code of codes) {
        if ((await checkNumber(code, token, method)).isWhitelisted) return code;
      }
      return null;
    }
    case 'telegram': {
      const code = SensorSettings.getTelegramCode();
      if (!code) return null;
      const status = await fetchStatus('telegram', code).catch(() => null);
      return status?.linked ? code : null;
    }
    case 'email':
      // Always shown: the user sees which address it goes to before agreeing.
      return null;
    default:
      return SensorSettings.getNotificationContact(method) || null;
  }
}
