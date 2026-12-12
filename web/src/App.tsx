import { Component, useEffect, useReducer, useRef, useState, type ReactNode } from 'react';
import {
  DOORBELL, failure, getBook, getBookActivity, getBookAgreements, getBookEntities, getBookMarket,
  getBookPortfolios, getBookPositions, getBookRisk, getBookStatus, getBookXva, getPaths, getSchema,
  getSeat, postDescribe,
} from './api';
import { CommandPalette } from './components/CommandPalette';
import { MayHere } from './components/Desk';
import { DocumentLoader } from './components/DocumentLoader';
import { EmptyState } from './components/EmptyState';
import { JobHeader } from './components/JobHeader';
import {
  ActivityDrawer, RecordPill, SeatControl, WorklistPill, waitingCount,
} from './components/Record';
import { ActivityToasts } from './components/Toast';
import { OPEN_FILE } from './desk';
import { DOMAINS, WORKSPACES } from './registry';
import { GO_CHORDS, parseHash, pickScreen, themeVars } from './route';
import {
  bookOwed, polled, ringsAhead, single, stripFrom, untilAnswered, worklistAt,
} from './spine';
import {
  AppContext, INITIAL, PAPER_TABS, clockOf, paperAt, paperOwed, ranAt, readBook, reducer, runHeld,
  seatClock, spineOf, xvaClock,
} from './state';

const BOOK_POLL_MS = 2000;

/** A workspace that throws while it draws says so in its own pane: the rail and every other
 * workspace stand, and opening one draws afresh. */
class Drawn extends Component<{ children: ReactNode }, { fault: string | null }> {
  state = { fault: null as string | null };
  static getDerivedStateFromError(error: unknown) { return { fault: String(error) }; }
  render() {
    return this.state.fault === null ? this.props.children
      : <div className="error-box">This screen could not be drawn: {this.state.fault}</div>;
  }
}
const RAIL_KEY = 'derivus:rail';

/** Each tab's label by its id, for a page's way back. */
const LABELS = Object.fromEntries(WORKSPACES.map((w) => [w.id, w.label]));
const TAB_IDS = WORKSPACES.map((w) => w.id);

export function App() {
  const [state, dispatch] = useReducer(reducer, INITIAL, (initial) => {
    const parsed = parseHash(location.hash, TAB_IDS);
    const picked = pickScreen(parsed);
    return {
      ...initial,
      tab: parsed ? parsed.tab : initial.tab,
      selection: picked
        ? { ...initial.selection, picks: { ...initial.selection.picks, [picked.screen]: picked.id } }
        : initial.selection,
    };
  });
  const [railCollapsed, setRailCollapsed] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(RAIL_KEY);
      if (saved === '1' || saved === '0') return saved === '1';
    } catch { /* storage blocked */ }
    return typeof window !== 'undefined' && window.innerWidth < 1280;
  });
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [activityOpen, setActivityOpen] = useState(false);
  const toggleRail = () => setRailCollapsed((was) => {
    const next = !was;
    try { localStorage.setItem(RAIL_KEY, next ? '1' : '0'); } catch { /* ignore */ }
    return next;
  });

  // global Ctrl+K omni-palette and `g <key>` view jump chords
  useEffect(() => {
    let chord = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPaletteOpen((was) => !was);
        return;
      }
      const tag = (event.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || event.ctrlKey || event.metaKey || event.altKey) {
        return;
      }
      if (chord) {
        chord = false;
        if (timer) clearTimeout(timer);
        const dest = GO_CHORDS[event.key.toLowerCase()];
        if (dest) {
          event.preventDefault();
          dispatch({ type: 'TAB', tab: dest });
        }
        return;
      }
      if (event.key === 'g') {
        chord = true;
        timer = setTimeout(() => { chord = false; }, 800);
      }
    };
    addEventListener('keydown', onKey);
    return () => {
      removeEventListener('keydown', onKey);
      if (timer) clearTimeout(timer);
    };
  }, []);

  // apply environment stripe and optional per-bank accent when /schema arrives
  useEffect(() => {
    for (const [name, value] of Object.entries(themeVars(state.schema))) {
      document.documentElement.style.setProperty(`--${name}`, value);
    }
  }, [state.schema]);

  // the schema, read until it answers - everything renders from it
  useEffect(() => untilAnswered(
    getSchema, (schema) => dispatch({ type: 'SCHEMA_LOADED', schema }),
    (error) => dispatch({ type: 'SCHEMA_FAILED', error: failure(error).error }), BOOK_POLL_MS), []);

  // the live book, if the service serves one - silence (a 404) just means "open a file instead"
  useEffect(() => {
    readBook(dispatch).catch(() => undefined);
  }, []);

  // a hidden window is nobody looking - the one thing the tab does not say
  const [visible, setVisible] = useState(document.visibilityState === 'visible');
  useEffect(() => {
    const onVisibility = () => setVisible(document.visibilityState === 'visible');
    addEventListener('visibilitychange', onVisibility);
    return () => removeEventListener('visibilitychange', onVisibility);
  }, []);

  // Where the record's strip has read up to, none before its first page, and the source the beat
  // compares the stamp with: refs, so the beat below is made once and never re-reads the history.
  const since = useRef<number | null>(null);
  const source = useRef(state.source);
  source.current = state.source;

  // THE BEAT, over the desk's own book and never a document opened from a file (`bookOwed`): the
  // status read says where the book and the record stand, the book is fetched only where its
  // stamp moved, and the strip's next page rides along where the record moved from it
  // (`stripFrom`) - all of it ONE transition, so a deal
  // booked by any client moves the clock once. One beat at a time (`single`), so a stalled
  // service stacks nothing; `spine` is read fresh each time, so a service restarted with a home
  // appears without a reload.
  const beat = useRef(single(async () => {
    try {
      const status = await getBookStatus();
      const from = stripFrom(status.spine, since.current);
      const [live, page] = await Promise.all([
        bookOwed(source.current, status.etag) ? getBook() : null,
        from === false ? null : getBookActivity(from ?? '')]);
      if (page) since.current = page.lsn;
      dispatch({ type: 'BEAT', etag: status.etag, live, spine: status.spine, page,
                 runs: ranAt(status) });
    } catch { /* the beat outlives a service restart */ }
  })).current;

  // it beats while the window is shown, and once on being shown again to catch up
  const beating = polled(state.source) && visible;
  useEffect(() => {
    if (!beating) return;
    beat();
    const timer = setInterval(beat, BOOK_POLL_MS);
    return () => clearInterval(timer);
  }, [beating, beat]);

  // THE DOORBELL, where the service rings one: a beat per head move, and the same read. A ring is
  // a NOTIFICATION AND NEVER A DELIVERY, so a stream a proxy closes, a ring that arrives twice and
  // one that arrives out of order all cost latency and never an event - the beat above reaches
  // every one of them on its own. Opened only on a shown desk that records: a box keeping no
  // home 404s this, and the browser would reconnect to that forever.
  const recording = state.record.spine !== null;
  useEffect(() => {
    if (!recording || !visible) return;
    const bell = new EventSource(DOORBELL);
    bell.onmessage = (ring) => {
      if (ringsAhead(JSON.parse(ring.data), since.current ?? 0)) beat();
    };
    return () => bell.close();
  }, [recording, visible, beat]);

  // The desk's two data views ride the ONE clock (`bookClock`): the book's etag the poll above
  // moves, and where the record stands - a booking, an amendment or a tick moves the first, an
  // approval or a record event the book prices off the second - and the numbers follow either.
  const clock = clockOf(state);
  // the clock each slice's answer in hand was read at: a tab taken again under the same clock asks
  // for nothing it already holds
  const answered = useRef<Record<string, string>>({});
  const owed = (slice: string, at: string, held: unknown) =>
    answered.current[slice] !== at || !held;

  // The risk verb RUNS the book on a miss, so it is priced while a desk is LOOKING at it, and only
  // for a seat the queue admits to a what-if: taking the tab prices it, every move of the clock
  // under that gaze re-prices it, and a tab left behind or a window gone hidden costs nothing.
  const riskWanted = ['risk', 'trade', 'xva', 'client'].includes(state.tab) && visible
    && runHeld(state) === null;
  const riskAt = seatClock(state);
  useEffect(() => {
    if (clock === null || riskAt === null || !riskWanted
        || !owed('risk', riskAt, state.risk.data)) return;
    let live = true;
    dispatch({ type: 'RISK_FETCHING' });
    getBookRisk()
      .then((risk) => {
        if (!live) return;
        dispatch({ type: 'RISK_LOADED', risk, clock });
        answered.current.risk = riskAt;
      })
      .catch((error) => { if (live) dispatch({ type: 'RISK_FAILED', ...failure(error) }); });
    return () => { live = false; };
  }, [riskWanted, riskAt]);

  // The XVA view is a file read, not a run: read on focus of a tab that shows an FVA, again
  // whenever the clock moves under it, which is what says a row is of an earlier book, or an
  // orphan, and whenever a run lands in that file while the book stands still (`xvaClock`).
  const onXva = ['xva', 'client', 'quote', 'trade', 'backoffice'].includes(state.tab);
  const xvaAt = xvaClock(state);
  useEffect(() => {
    if (clock === null || xvaAt === null || !onXva || !owed('xva', xvaAt, state.xva.data)) return;
    let live = true;
    dispatch({ type: 'XVA_FETCHING' });
    getBookXva()
      .then((xva) => {
        if (!live) return;
        dispatch({ type: 'XVA_LOADED', xva, clock });
        answered.current.xva = xvaAt;
      })
      .catch((error) => { if (live) dispatch({ type: 'XVA_FAILED', ...failure(error) }); });
    return () => { live = false; };
  }, [xvaAt, onXva]);

  // The market the book prices on and where this box reads the files it names, read on the same
  // etag so a write anywhere repaints them. The market is asked with the stamp held, through a ref
  // so the read stays keyed on the source alone: it crosses the wire only where it moved.
  const stamp = useRef<string>();
  stamp.current = state.market.data?.stamp;
  useEffect(() => {
    if (state.source?.kind !== 'book') return;
    let live = true;
    getBookMarket(stamp.current)
      .then((market) => { if (live) dispatch({ type: 'MARKET_LOADED', market }); })
      .catch((error) => { if (live) dispatch({ type: 'MARKET_FAILED', ...failure(error) }); });
    getPaths()
      .then((paths) => { if (live) dispatch({ type: 'PATHS_LOADED', paths }); })
      .catch((error) => { if (live) dispatch({ type: 'PATHS_FAILED', ...failure(error) }); });
    return () => { live = false; };
  }, [state.source]);

  // The record's paper and the holdings under it, for every screen that names its clients,
  // groups the book by them or signs its tickets: each part a screen shows read while it is looked
  // at on a desk that records - the holdings once per clock and seat, the paper once per
  // declaration of it (`paperAt`) - however often the tabs that show it are taken.
  const paperWanted = PAPER_TABS.includes(state.tab) && visible && recording;
  const at = paperAt(state);
  useEffect(() => {
    if (at === null || !paperWanted) return;
    const owes = paperOwed(state.tab, state.paper.data, answered.current, at);
    if (!owes.paper && !owes.holdings) return;
    let live = true;
    dispatch({ type: 'PAPER_FETCHING' });
    Promise.all([owes.paper && Promise.all([getBookEntities(), getBookAgreements()]),
                 owes.holdings && Promise.all([getBookPositions(), getBookPortfolios()])])
      .then(([signed, held]) => {
        if (!live) return;
        dispatch({ type: 'PAPER_LOADED', paper: {
          ...(signed && { entities: signed[0].entities, agreements: signed[1].agreements,
                          unstated: signed[1].settlement_state, filled: signed[1].filled,
                          lacksRefused: signed[1].lacks_refused }),
          ...(held && { positions: held[0].positions,
                        nodes: held[1].portfolios.map((node) => node.path) }) } });
        if (signed) answered.current.paper = at.paper;
        if (held) answered.current.holdings = at.holdings;
      })
      .catch((error) => { if (live) dispatch({ type: 'PAPER_FAILED', ...failure(error) }); });
    return () => { live = false; };
  }, [at?.paper, at?.holdings, paperWanted, state.tab]);

  // What the seat may do, asked again where the seat or the record's head moved. A refusal - no
  // seat named, under grants - stands in its place; any other failure leaves acts to the service.
  const grantsAt = worklistAt(spineOf(state), state.seat);
  useEffect(() => {
    if (grantsAt === null) return;
    let live = true;
    const asked = state.seat;
    const held = (grants: typeof state.grants) => {
      if (live) dispatch({ type: 'GRANTS', grants });
    };
    getSeat()
      .then((read) => held({ asked, read, refused: null }))
      .catch((error) => {
        const { status, error: refused } = failure(error);
        held({ asked, read: null, refused: status === 422 ? refused : null });
      });
    return () => { live = false; };
  }, [grantsAt]);

  // describe whenever the document moves, for a seat the queue admits to a what-if as it admits a
  // describe: a held seat's ask is refused and files a denial
  const describable = runHeld(state) === null;
  useEffect(() => {
    if (!state.doc || !describable) return;
    let live = true;
    postDescribe(state.doc)
      .then((describe) => { if (live) dispatch({ type: 'DESCRIBED', describe }); })
      .catch(() => undefined);
    return () => { live = false; };
  }, [state.doc, describable]);

  // tab mirrored to the hash - back/forward and MCP deep links (#/surface/target) for free
  useEffect(() => {
    const current = parseHash(location.hash, TAB_IDS);
    if (!current || current.tab !== state.tab) location.hash = state.tab;
  }, [state.tab]);
  useEffect(() => {
    const onHash = () => {
      const parsed = parseHash(location.hash, TAB_IDS);
      if (!parsed) return;
      const picked = pickScreen(parsed);
      if (picked) dispatch({ type: 'PICK', screen: picked.screen, id: picked.id });
      dispatch({ type: 'TAB', tab: parsed.tab });
    };
    addEventListener('hashchange', onHash);
    return () => removeEventListener('hashchange', onHash);
  }, []);

  const open = WORKSPACES.find((w) => w.id === state.tab) ?? WORKSPACES[0];
  const Active = open.view;
  // a file a desk that records shows as a copy: a state of the desk, said in the service's words
  const copy = state.source?.kind === 'local' && state.source.note;

  const env = state.schema?.environment;
  const brand = state.schema?.brand;
  const opsCount = waitingCount(state.record.worklist);

  return (
    <AppContext.Provider value={{ state, dispatch, labels: LABELS }}>
      <div className="app">
        <div className="env-stripe" aria-hidden="true" />
        <header className="masthead">
          <button type="button" className="rail-toggle ghost" onClick={toggleRail}
                  title={railCollapsed ? 'Expand navigation rail' : 'Collapse navigation rail'}>
            ☰
          </button>
          <h1>
            {brand?.logo_url
              ? <img className="brand-logo" src={brand.logo_url} alt="" />
              : <span>▮</span>}
            {' '}{brand?.name ?? 'derivus'}
          </h1>
          {env && <span className={`env-pill env-${env.tone.toLowerCase()}`}>{env.name}</span>}
          <DocumentLoader />
          <button type="button" className="omni-trigger" onClick={() => setPaletteOpen(true)}>
            <span>Jump to view, trade, client…</span>
            <kbd>Ctrl+K</kbd>
          </button>
          <span className="spacer" />
          <WorklistPill />
          <RecordPill open={activityOpen} onToggle={() => setActivityOpen((was) => !was)} />
          <SeatControl />
          {state.schema && <span className="version">v{state.schema.engine_version}</span>}
        </header>
        <div className="workbench">
          <aside className={`rail${railCollapsed ? ' collapsed' : ''}`}>
            {DOMAINS.map((domain) => (
              <div key={domain} className="rail-group">
                {!railCollapsed && <div className="rail-domain">{domain}</div>}
                {WORKSPACES.filter((w) => w.domain === domain).map((workspace) => (
                  <button
                    key={workspace.id}
                    type="button"
                    className={`rail-item${state.tab === workspace.id ? ' active' : ''}`}
                    title={workspace.label}
                    onClick={() => dispatch({ type: 'TAB', tab: workspace.id })}
                  >
                    <span className="rail-glyph">{workspace.short}</span>
                    {!railCollapsed && <span className="rail-label">{workspace.label}</span>}
                    {workspace.id === 'backoffice' && opsCount > 0 && (
                      <span className="rail-badge">{opsCount}</span>
                    )}
                  </button>
                ))}
              </div>
            ))}
          </aside>
          <div className="canvas">
            <JobHeader />
            {state.schemaError && (
              <div className="error-box">The service is not answering: {state.schemaError}</div>
            )}
            {state.docError && <div className="error-box">{state.docError}</div>}
            {copy && <div className="note">{copy}</div>}
            {state.market.error && <div className="error-box">{state.market.error}</div>}
            {state.doc && <MayHere acts={open.acts} />}
            {!state.doc ? (
              <EmptyState title="No document loaded." hint={OPEN_FILE} />
            ) : (
              <Drawn key={open.id}><Active /></Drawn>
            )}
          </div>
        </div>
        <ActivityDrawer open={activityOpen} onClose={() => setActivityOpen(false)} />
        <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
        <ActivityToasts />
      </div>
    </AppContext.Provider>
  );
}
