// Structured hash routing and environment/brand theming — pure functions, zero router library.

import type { Descriptor, Schema } from './types';

export const TONE_COLORS: Record<string, string> = {
  prod: '#16803c',
  uat: '#b54708',
  scratch: '#b42318',
  legacy: '#64748b',
};

const SURFACE_TAB: Record<string, string> = {
  ops: 'backoffice',
};

const PICKABLE = new Set(['trade', 'client', 'paper', 'quote', 'market']);

export type ParsedRoute = {
  tab: string;
  target: string | null;
  params: Record<string, string>;
};

export function envStripeColor(tone: string | undefined): string {
  if (!tone) return TONE_COLORS.legacy;
  if (/^#[0-9a-fA-F]{3,8}$/.test(tone)) return tone;
  return TONE_COLORS[tone.toLowerCase()] ?? TONE_COLORS.legacy;
}

/** CSS custom-property suffix -> value (`'env-stripe'`, `'accent'`), applied with `--` at boot. */
export function themeVars(schema: Schema | null): Record<string, string> {
  if (!schema) return {};
  const vars: Record<string, string> = {
    'env-stripe': envStripeColor(schema.environment?.tone),
  };
  const accent = schema.brand?.accent;
  if (accent && /^#[0-9a-fA-F]{3,8}$/.test(accent)) {
    vars.accent = accent;
  }
  return vars;
}

export function parseHash(hash: string, validTabs: readonly string[]): ParsedRoute | null {
  const cleaned = hash.replace(/^#\/?/, '');
  if (!cleaned) return null;
  const [pathPart, queryPart = ''] = cleaned.split('?');
  const segments = pathPart.split('/').filter(Boolean);
  if (!segments.length) return null;
  const tab = SURFACE_TAB[segments[0]] ?? segments[0];
  if (!validTabs.includes(tab)) return null;
  let target: string | null = null;
  if (segments.length > 1) {
    try {
      target = decodeURIComponent(segments.slice(1).join('/'));
    } catch {
      target = segments.slice(1).join('/');
    }
  }
  const params: Record<string, string> = {};
  if (queryPart) {
    for (const [key, value] of new URLSearchParams(queryPart).entries()) {
      params[key] = value;
    }
  }
  return { tab, target, params };
}

export function pickScreen(route: ParsedRoute | null): { screen: string; id: string } | null {
  if (!route || !route.target || !PICKABLE.has(route.tab)) return null;
  return { screen: route.tab, id: route.target };
}

/** Partition declared fields into the primary (economic / required / stated / complex shapes) and
 * the defaults (optional scalar fields left at their declared default). Only folds when there are
 * at least `minFold` defaulted scalars beside at least one primary field so small cards stay flat.
 * Undeclared keys are handled separately and never folded. */
export function splitDefaults(
  declared: [string, Descriptor][],
  values: Record<string, unknown>,
  isBlankFn: (v: unknown) => boolean,
  minFold = 4,
): { primary: [string, Descriptor][]; defaults: [string, Descriptor][] } {
  const primary: [string, Descriptor][] = [];
  const defaults: [string, Descriptor][] = [];
  for (const entry of declared) {
    const [key, desc] = entry;
    const stated = !isBlankFn(values[key]);
    const complex = desc.widget === 'Container' || desc.widget === 'Table'
      || desc.widget === 'Curve' || desc.widget === 'Surface';
    if (desc.required || stated || complex) {
      primary.push(entry);
    } else {
      defaults.push(entry);
    }
  }
  if (!primary.length || defaults.length < minFold) {
    return { primary: declared, defaults: [] };
  }
  return { primary, defaults };
}

/** Short `g <key>` navigation chords: the key after `g` and the tab it opens. */
export const GO_CHORDS: Record<string, string> = {
  b: 'blotter',
  q: 'quote',
  r: 'risk',
  x: 'xva',
  p: 'pnl',
  o: 'backoffice',
  c: 'client',
  m: 'market',
};

