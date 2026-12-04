// One function per service endpoint, same-origin: vite proxies in dev, the service serves the
// build at /ui in production. No client class - the endpoints are the vocabulary.

import type { SpreadRequest } from './desk';
import type { MarkedDays, Pnl } from './pnl';
import type { Agreement, Entity, Position } from './positions';
import type {
  Acceptance, ActivityPage, BookCollateral, BookMarket, BookMarkets, BookResponse, BookRisk,
  BookStatus, BookXva,
  CalculationOutcome, ChargeAsk, PendingQuote, QuoteGiven, QuoteRead,
  CalculationsAnswer, CloseVerdict, CurveOutcome, CurvesAnswer, Decided, DescribeResult,
  DiaryView, JobDoc, Moved, PathMaps,
  PathsAnswer, Reconcile, Recorded, RefusalCode, ResultSummary, Schema, SeatGrants,
  SecuritiesAnswer,
  SeedOutcome, SettlementState, TablePage, ValidateResult, Worklist, XvaProfile,
} from './types';

/** Where this browser keeps who it acts as: the ID token a deployment's sign-in stored, else the
 * seat the settings control names - which the record files a write under, and reads by. */
export const TOKEN = 'derivus.token';
export const SEAT = 'derivus.seat';

/** One of the two, or nothing where storage is blocked or holds none. */
export function stored(key: string): string {
  try {
    return localStorage.getItem(key) ?? '';
  } catch {
    return '';
  }
}

/** The seat a request names: the settings control's, where no token proves one. */
const seat = () => (stored(TOKEN) ? '' : stored(SEAT));

/** A write's body naming the seat, and a read's path asking as it - which `call` does: the seat
 * joined to what the path's query asks, and no `?` left on a path whose query asks nothing. */
const signed = <T extends object>(body: T) => (seat() ? { ...body, actor: seat() } : body);
const seated = (path: string) => {
  const [base, query] = path.split('?');
  const asked = [query, seat() && `actor=${encodeURIComponent(seat())}`].filter(Boolean).join('&');
  return asked ? `${base}?${asked}` : base;
};

/** A refusal: its status, the service's sentence, and its kind's stable name (`code`) or null. */
export class ApiError extends Error {
  status: number;
  code: RefusalCode | null;
  constructor(status: number, message: string, code: RefusalCode | null = null) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

/** What a desk is told where an act names no seat and the deployment wants one. */
export const NO_SEAT = 'No seat is set, and this desk files every act under the seat that asks: '
  + 'type yours in the seat box at the top right.';

/** A thrown error as a view renders it: the status, the service's OWN wording and the refusal's
 * `code`. Anything that is not an `ApiError` - the network being down - reads as itself. The one
 * rewording is a seat named by nobody (`no_actor`), which the desk fixes in its own box. */
export function failure(error: unknown):
  { status: number | null; error: string; code: RefusalCode | null } {
  if (!(error instanceof ApiError)) return { status: null, code: null, error: String(error) };
  return { status: error.status, code: error.code,
           error: error.code === 'no_actor' ? NO_SEAT : error.message || `HTTP ${error.status}` };
}

/** One request, a refusal thrown as the `ApiError` `failure` reads: the service's sentence, its
 * `detail`, where it sends one - printing the JSON envelope at a reader would put a second author
 * between the engine and the desk - else the body, and the refusal's `code`. */
async function send(method: string, path: string, body?: unknown): Promise<Response> {
  const token = stored(TOKEN);
  const response = await fetch(method === 'GET' ? seated(path) : path, {
    method,
    headers: {
      ...(body === undefined ? {} : { 'content-type': 'application/json' }),
      ...(token ? { authorization: `Bearer ${token}` } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const text = await response.text();
    let said: { detail?: unknown; code?: unknown } = {};
    try { said = JSON.parse(text) ?? {}; } catch { /* not JSON: the body is the message */ }
    throw new ApiError(response.status,
      typeof said.detail === 'string' ? said.detail : text.slice(0, 500) || response.statusText,
      typeof said.code === 'string' ? said.code as RefusalCode : null);
  }
  return response;
}

const call = async <T>(method: string, path: string, body?: unknown): Promise<T> =>
  (await send(method, path, body)).json() as Promise<T>;

export type BookDealOutcome = {
  written: boolean;
  deal_path?: string;
  refused?: string[];
  etag?: string;
};

export const getSchema = () => call<Schema>('GET', '/schema');
export const getBook = () => call<BookResponse>('GET', '/book');
// a job file filed and served as the book, or with neither argument the desk's own served again:
// an undefined key stays off the wire, so that body is `{}`
export const openBook = (name?: string, document?: JobDoc) =>
  call<{ path: string; etag: string }>('POST', '/book/open', { name, document });
// one endpoint and a deal's vocabularies, each signed: fields merged into the deal at a path, and
// a fill of the position the node at a path is held in
const postDeal = <T>(body: Record<string, unknown>) =>
  call<T>('POST', '/book/deals', signed(body));
export const amendDeal = (dealPath: string, fields: Record<string, unknown>) =>
  postDeal<Acceptance>({ action: 'amend', deal_path: dealPath, fields });
// the market the book prices on: the file it names with its explicit block merged over it, named
// by a stamp - asked with the one held, it answers no market while that one is current
export const getBookMarket = (stamp = '') =>
  call<BookMarket>('GET', `/book/market?stamp=${stamp}`);
// the market tick, one endpoint and three vocabularies: a price factor's values, whole quote
// blocks - which the verb value-updates and bootstraps in the same atomic write - or the block's
// own entries retired, each by its path from the section down, so the file's stands again. Every
// write of the market or its set-up below is signed: a recording desk takes it from `mark` alone
const postMarket = (body: Record<string, unknown>) =>
  call<BookDealOutcome>('POST', '/book/market', signed(body));
export const patchMarket = (factor: string, fields: Record<string, unknown>) =>
  postMarket({ patch: { [factor]: fields } });
export const tickMarket = (quotes: Record<string, unknown>) => postMarket({ quotes });
export const retireMarket = (paths: string[][]) => postMarket({ retire: paths });
// the desk's own scope, fetched and installed as a queued job - polled like an execute
export const tickBloomberg = () =>
  call<{ result_id: string; status: string }>('POST', '/book/bloomberg', signed({}));
// the bootstrap's own dials: merged into one declared entry, then the market re-bootstrapped
export const configureBook = (section: string, entry: string, fields: Record<string, unknown>) =>
  call<BookDealOutcome>('POST', '/book/configure', signed({ section, entry, fields }));
// the curves: the book's blocks read back as the definitions they are beside the ones this
// workstation's seed could set up, and one request that authors a curve from its benchmark rows,
// solves it and bootstraps - or refuses in its own words with the file untouched
export const getCurves = () => call<CurvesAnswer>('GET', '/book/curve');
export const configureCurve = (request: Record<string, unknown>) =>
  call<CurveOutcome>('POST', '/book/curve', signed(request));
// a counterparty's credit curve from its spreads, written under the acting seat as the quotes block
// the engine solves the curve from
export const stateSurvival = (request: SpreadRequest) =>
  call<BookDealOutcome & { factor: string; block: string }>('POST', '/book/survival',
                                                            signed(request));
// the ticker vocabulary: the candidates this desk could quote, what a terminal verified about
// them and every knot's own print in one read; one entry of the desk's own seed merged; and the
// terminal round trip that rewrites the map, queued and polled like an execute
export const getSecurities = () => call<SecuritiesAnswer>('GET', '/book/securities');
export const configureSecurities = (request: Record<string, unknown>) =>
  call<SeedOutcome>('POST', '/book/securities', signed(request));
export const verifySecurities = (scope: Record<string, unknown>) =>
  call<{ result_id: string; status: string }>('POST', '/book/securities/verify', signed(scope));
// the desk's two data views. Both are GETs: the risk verb runs the book on a cache miss and
// answers from the cache afterwards, and the XVA verb never runs anything at all - a recalc is
// asked for through the MCP verbs, and this client does not have that vocabulary on purpose.
export const getBookRisk = () => call<BookRisk>('GET', '/book/risk');
export const getBookXva = () => call<BookXva>('GET', '/book/xva');
// every set's credit run asked, as the chat asks it: the sets queued, each row moving as it lands
export const postBookXva = () => call<{ queued: { reference: string; result_id: string }[] }>(
  'POST', '/book/xva', signed({ netting_sets: null }));
// one set's exposure profile, off its row, read when the set is opened
export const getXvaProfile = (reference: string) =>
  call<XvaProfile>('GET', `/book/xva/${encodeURIComponent(reference)}/profile`);
// the record's four readings. `status` carries the pin and how far the record has moved since,
// which is a walk; `reconcile` says what the two disagree ABOUT and folds at the head, so it is
// asked for when the counts say there is something and never on the poll's own beat
export const getBookStatus = () => call<BookStatus>('GET', '/book/status');
// an EMPTY cursor is no `since` at all - the newest page, which is a strip's first paint - and
// the `lsn` a page answers is the cursor the next one is asked with; `about` asks for one trade's
// rows alone by its deal path, through its restrikes, or a client's by an agreement or its entity
export type About = { deal_path: string } | { agreement: string } | { entity: string };
export const getBookActivity = (since: number | '', about?: About) =>
  call<ActivityPage>('GET', `/book/activity?since=${since}${Object.entries(about ?? {})
    .map(([key, value]) => `&${key}=${encodeURIComponent(value)}`).join('')}`);
// the doorbell is the one endpoint that is a STREAM, so it is a path an `EventSource` opens
// rather than a call: a beat per head move, carrying a position and nothing else
export const DOORBELL = '/spine/doorbell';
export const getBookMarkets = () => call<BookMarkets>('GET', '/book/markets');
export const getBookReconcile = () => call<Reconcile>('GET', '/book/reconcile');
// what waits on somebody, asked where the head or the file moved and never on the beat
export const getWorklist = () => call<Worklist>('GET', '/book/worklist');
// the back office: the fact that clears a row, whether a day's close is legal, and the close
// itself - which the service declares only behind that same verdict
export const postTransition = (fact: Record<string, unknown>) =>
  call<Recorded>('POST', '/book/transition', signed(fact));
// the collateral each agreement calls on the book's own day, read on the close marked for it
export const getBookCollateral = () => call<BookCollateral>('GET', '/book/collateral');
export const getCloseCheck = (date: string) =>
  call<CloseVerdict>('GET', `/book/close/check?date=${date}`);
// what falls due on or before a day, as the diary answers it to every seat that reads the book;
// and that day's settlement file, struck under a seat holding settle, as the text it came as
export const getDiary = (dueBefore: string) =>
  call<DiaryView>('GET', `/book/diary?due_before=${dueBefore}`);
export const strikeSettlements = async (dueBefore: string) =>
  (await send('POST', '/book/settlements', signed({ due_before: dueBefore }))).text();
export const postClose = (date: string) => call<Recorded>('POST', '/book/close', signed({ date }));
// a verdict on a ticket under the acting seat: signed, or refused with the reason on the row
export const approveTicket = (ticket: string) =>
  call<Decided>('POST', '/book/approve', signed({ ticket }));
export const rejectTicket = (ticket: string, reason: string) =>
  call<Decided>('POST', '/book/reject', signed({ ticket, reason }));
// the positions standing, each where the file holds it with the status its ticket reads, the paper
// they sit under and the declared tree - the keys the grouped views file the book by
export const getBookPositions = () => call<{ positions: Position[] }>('GET', '/book/positions');
export const getBookPortfolios = () =>
  call<{ portfolios: { path: string }[] }>('GET', '/book/portfolios');
// the P&L: the days it can run between, and what the book made between two of them
export const getMarkedDays = () => call<MarkedDays>('GET', '/book/marks');
/** The book marked at the close standing for its day - the route the chat's own tool takes -
 * queued as a standing run whose attestation the record files. */
export const postMarks = (_?: unknown) => call<{
  result_id: string; status: string; market: string; close_lsn: number; instruments: number;
}>('POST', '/book/marks', signed({}));
export const getPnl = (query: string) => call<Pnl>('GET', `/book/pnl?${query}`);
export const getBookEntities = () => call<{ entities: Entity[] }>('GET', '/book/entities');
export const getBookAgreements = () =>
  call<{ agreements: Agreement[]; settlement_state: SettlementState;
          filled: Record<string, string>; lacks_refused: string[] | null }>(
    'GET', '/book/agreements');
// the paper, declared under the acting seat: an entity, and an agreement whose terms are its set
export const declareEntity = (entity: Record<string, unknown>) =>
  call<Recorded>('POST', '/book/entities', signed(entity));
export const declareAgreement = (agreement: Record<string, unknown>) =>
  call<Recorded>('POST', '/book/agreements', signed(agreement));
// what filing a form's terms would move of the agreement in force, asked before it, filing nothing
export const restatementMoves = (agreement: string, terms: Record<string, unknown>) =>
  call<{ changed: Moved[] | null }>('POST', '/book/agreements/moved', { agreement, terms });
// the desk's own named calculations: kept on this workstation beside the book, saved one at a time
// (a null removes one), and run over the live book - whole or one subtree - in the curiosity lane,
// the answer carrying the job the run prices
export const getCalculations = () => call<CalculationsAnswer>('GET', '/calculations');
export const saveCalculation = (name: string, calculation: Record<string, unknown> | null) =>
  call<CalculationOutcome>('POST', '/calculations', { name, calculation });
export const runCalculation = (name: string, dealPath?: string) =>
  call<{ result_id: string; status: string; document: JobDoc }>('POST', '/calculations/run',
    signed(dealPath === undefined ? { name } : { name, deal_path: dealPath }));
// where this workstation reads the files a job names: the two maps the service keeps on this box,
// never in a job, beside a row per file the served book names; a save replaces both maps whole
export const getPaths = () => call<PathsAnswer>('GET', '/paths');
export const savePaths = (maps: PathMaps) => call<PathsAnswer>('POST', '/paths', signed(maps));
// a quote: a structure priced against the book under the acting seat - queued and polled like an
// execute, the quote landing under the run's `stats.Quote` - the pending trade its id names, the
// spreadsheet a client is sent, and the acceptance that books it
export const quoteStructure = (request: Record<string, unknown>) =>
  call<{ result_id: string; status: string }>('POST', '/book/structure', signed(request));
export const getQuote = (id: string) =>
  call<PendingQuote>('GET', `/book/quote/${encodeURIComponent(id)}`);
export const QUOTE_SHEET = (id: string) => `/book/quote/${encodeURIComponent(id)}/sheet`;
export const getQuoteSheet = async (id: string) => (await send('GET', QUOTE_SHEET(id))).blob();
export const acceptQuote = (id: string) =>
  call<Acceptance>('POST', '/book/quote', signed({ quote_id: id }));
// what a trade does to its client's credit numbers, asked of a quote or of a trade the book holds:
// its netting set priced with the trade and without it on the same paths, queued and polled like
// an execute, the answer under the run's `stats.Increment` - a what-if, which writes nothing
export const askCharge = (of: ChargeAsk) =>
  call<{ result_id: string; status: string }>('POST', '/book/price',
                                              signed({ ...of, xva_increment: true }));
// ---- the desk's quotes ----
// every quote the desk has given, newest first, with where each stands at the read
export const getQuotes = () => call<QuoteRead & { quotes: QuoteGiven[] }>('GET', '/book/quotes');
// ---- a trade's own page ----
// a signed change of the position the file's node at `dealPath` is held in, at a price - an unwind
// is a fill toward nothing - answered with the booking fields an acceptance answers
export const fillDeal = (dealPath: string, fill: Record<string, unknown>) =>
  postDeal<Acceptance>({ action: 'fill', deal_path: dealPath, ...fill });
export const postDescribe = (doc: JobDoc) =>
  call<DescribeResult>('POST', '/describe', signed(doc));
export const postValidate = (doc: JobDoc) =>
  call<ValidateResult>('POST', '/validate', signed(doc));
export const postExecute = (doc: JobDoc) =>
  call<{ result_id: string; status: string }>('POST', '/execute', signed(doc));
export const getResult = (id: string) => call<ResultSummary>('GET', `/results/${id}`);
export const getTable = (id: string, table: string, offset = 0, limit?: number,
                         width?: number) =>
  call<TablePage>('GET', `/results/${id}/${table}?offset=${offset}${
    limit === undefined ? '' : `&limit=${limit}`}${
    width === undefined ? '' : `&width=${width}`}`);
// ---- what the seat asking may do, and over which nodes ----
export const getSeat = () => call<SeatGrants>('GET', '/book/seat');
// two paths the service answers as the file a browser saves, a table whole at full precision and
// the served book byte for byte, each asked through `saveFile`
export const tableCsv = (id: string, table: string) => `/results/${id}/${table}?format=csv`;
export const BOOK_DOCUMENT = '/book/document';

/** `blob` saved as the file `name`, as a browser saves a download. */
export function saveBlob(name: string, blob: Blob): void {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  URL.revokeObjectURL(link.href);
}

/** The file the service answers at `path`, asked as this client's own signed request - a link
 * carries no token, which a deployment checking tokens refuses - and saved under the name the
 * answer gives it. */
export async function saveFile(path: string): Promise<void> {
  const answer = await send('GET', path);
  const named = /filename\*=utf-8''([^;]+)|filename="([^"]+)"/i.exec(
    answer.headers.get('content-disposition') ?? '');
  saveBlob(named?.[1] ? decodeURIComponent(named[1]) : named?.[2] ?? '', await answer.blob());
}
