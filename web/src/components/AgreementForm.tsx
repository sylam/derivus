// Legal agreement terms display and declaration / restatement form.

import { Fragment, useEffect, useRef, useState } from 'react';
import { declareAgreement, failure, restatementMoves } from '../api';
import { SET } from '../blotter';
import { entityText } from '../desk';
import type { Agreement, Entity } from '../positions';
import { clearsNone, useApp } from '../state';
import { COLLATERAL, fieldName, heldAt, onPaper, statedOnly } from '../tokens';
import type { Schema, Section, SettlementState } from '../types';
import { Gated, Term } from './Desk';
import { DealPanels } from './FieldView';

/** Declaration outcome: the record's position it landed at, or the service's refusal sentence. */
export type Said = { refused: string } | { lsn: number } | null;

/** What a declaration answered: where it stands on the record, said as the record's strip says a
 * position on it, or the refusal in the service's words - in a box, or `inline` beside a form. */
export function Declared({ said, inline = false }: { said: Said; inline?: boolean }) {
  if (!said) return null;
  if ('refused' in said) {
    return inline ? <span className="refusal">{said.refused}</span>
      : <div className="error-box">{said.refused}</div>;
  }
  const landed = (
    <span className="hint">declared, on the record at{' '}
      <b className="mono"><Term of={{ answer: 'ActivityRow', name: 'lsn' }}>LSN</Term>{' '}
        {said.lsn}</b></span>
  );
  return inline ? landed : <div>{landed}</div>;
}

/** Agreement terms via DealPanels, omitting settlement state, and read back from a set the service
 * reads uncollateralised (`bare`) only what they state, collateral it does not have meaning
 * nothing; a term the service `filled` from the declaration says so where unstated. */
export function AgreementTerms({ schema, terms, unstated, onChange, bare = false, filled = {} }: {
  schema: Schema; terms: Record<string, unknown>; unstated: SettlementState;
  onChange?: (terms: Record<string, unknown>) => void; bare?: boolean;
  filled?: Record<string, string>;
}) {
  return (
    <DealPanels deal={terms} schema={schema} own tables={!!onChange}
                filled={Object.fromEntries(Object.entries(filled).map(([path, key]) => [path, (
                  <span className="hint">filled by the service from the agreement's{' '}
                    <Term of={{ answer: 'Agreement', name: key }}>{key}</Term></span>)]))}
                cut={(fields) => onPaper(bare ? statedOnly(fields, terms, [COLLATERAL]) : fields,
                                         unstated)}
                onAmend={onChange && (async (key, wire) => {
                  onChange({ ...terms, [key]: wire });
                  return null;
                })} />
  );
}

/** Form to declare a new agreement or restate an existing one, highlighting moved terms. */
export function AgreementForm({ schema, entities, agreements, unstated, from }: {
  schema: Schema; entities: Entity[]; agreements: Agreement[]; unstated: SettlementState;
  from?: Partial<Agreement>;
}) {
  const { state } = useApp();
  const hold = clearsNone(state, 'agreement_declared');
  const [named, setNamed] = useState({
    agreement: from?.agreement ?? '', entity: from?.entity ?? '', kind: from?.kind ?? '' });
  const [terms, setTerms] = useState<Record<string, unknown>>(from?.terms ?? { Object: SET });
  const [said, setSaid] = useState<Said>(null);
  const card = useRef<HTMLElement>(null);
  useEffect(() => { if (from) card.current?.scrollIntoView({ block: 'start' }); }, [from]);
  const held = agreements.find((row) => row.agreement === named.agreement);
  // what filing the form would move of the terms in force, the service's reading, asked anew as
  // the terms or the declaration standing move
  const [moved, setMoved] = useState<{ fields: string[] } | { refused: string } | null>(null);
  useEffect(() => {
    if (!held) {
      setMoved(null);
      return undefined;
    }
    let asked = true;
    restatementMoves(held.agreement, terms).then(
      (answer) => asked && setMoved({ fields: (answer.changed ?? []).map((row) => row.field) }),
      (error) => asked && setMoved({ refused: failure(error).error }));
    return () => { asked = false; };
  }, [held?.agreement, held?.lsn, terms]);

  async function declare() {
    try {
      setSaid({ lsn: (await declareAgreement({ ...named, terms })).recorded.lsn });
      // filed, the form starts the next agreement from the declared defaults
      setNamed({ agreement: '', entity: '', kind: '' });
      setTerms({ Object: SET });
    } catch (error) {
      setSaid({ refused: failure(error).error });
    }
  }

  // each settlement-state key by its name, its sentence behind Term where the set declares it
  const declared: Section = Object.assign({}, ...(schema.Instrument.types[SET] ?? [])
    .map((section) => schema.Instrument.sections[section]));
  const words = (keys: string[]) => keys.map((key, at) => (
    <Fragment key={key}>{at > 0 && ', '}
      <Term of={{ store: 'Instrument', type: SET, name: heldAt(declared, key) ?? key }}>
        {fieldName(key)}</Term></Fragment>));
  return (
    <section className="card" ref={card}>
      <h3>{held ? `Restate ${held.agreement}` : 'Declare an agreement'}</h3>
      <Gated hold={hold}>
      <div className="statusrow">
        <input placeholder="agreement" value={named.agreement}
               onChange={(event) => setNamed({ ...named, agreement: event.target.value })} />
        <select value={named.entity} aria-label="entity"
                onChange={(event) => setNamed({ ...named, entity: event.target.value })}>
          <option value="">with entity…</option>
          {entities.map((row) => (
            <option key={row.entity} value={row.entity}>{entityText(entities, row.entity)}</option>
          ))}
        </select>
        <input placeholder="kind (ISDA 2002 with CSA)" value={named.kind}
               onChange={(event) => setNamed({ ...named, kind: event.target.value })} />
        <button className="ghost" onClick={declare}>
          <Term of={{ act: 'agreement_declared' }}>
            {held ? 'restate the agreement' : 'declare the agreement'}</Term>
        </button>
      </div>
      {held && (
        <div className="banner">
          {named.agreement} is in force: filing this restates it whole, every term left out going
          back to its default.{' '}
          {moved && 'fields' in moved && (moved.fields.length
            ? `Terms that differ from the version in force: ${moved.fields.join(', ')}.`
            : 'No term differs from the version in force yet.')}
          {moved && 'refused' in moved && <span className="refusal">{moved.refused}</span>}
        </div>
      )}
      <Declared said={said} />
      {unstated.fields.length + unstated.collateral_columns.length > 0 && (
        <div className="note">Paper states no {words(unstated.fields)}, nor a collateral row's{' '}
          {words(unstated.collateral_columns)}: those are{' '}
          <Term of={{ answer: 'AgreementsView', name: 'settlement_state' }}>settlement state</Term>,
          which the record holds from each collateral settlement the Back Office files.</div>
      )}
      <AgreementTerms schema={schema} terms={terms} unstated={unstated} onChange={setTerms}
                      filled={state.paper.data?.filled} />
      </Gated>
    </section>
  );
}
