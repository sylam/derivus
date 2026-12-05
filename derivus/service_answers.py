########################################################################
# Copyright (C)  Shuaib Osman (vretiel@gmail.com)
# This file is part of Derivus.
#
# Derivus is free for noncommercial use under the terms of the PolyForm
# Noncommercial License 1.0.0. You should have received a copy of the license
# along with Derivus. If not, see
# <https://polyformproject.org/licenses/noncommercial/1.0.0>.
#
# Derivus is distributed WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
########################################################################

"""Declarative Answer schemas served on `GET /schema` under `Answer`.

Each subclass of `schema.Answer` documents one HTTP response payload shape for `GET /schema`,
the web UI's `Term` tooltips, and `web/scripts/answer_types.py`.
"""

from . import spine, structures
from .schema import Answer, F


class ResultJob(Answer):
    """`GET /results/{result_id}/job`: the job documents a run of the book loaded, standing
    alone."""
    fields = [
        F('result_id', 'Text',
          description="The identifier the run's numbers are filed under"),
        F('jobs', 'Table',
          description='Each job document the run loaded, in the order it ran them, its market data '
                      "file read in, so that alone in the engine it prices the run's numbers")]


class DealMark(Answer):
    """One node's mark in the consolidated risk: a top-level node, or a trade a set holds."""
    fields = [
        F('reference', 'Text', description="The node's reference in the book"),
        F('deal_path', 'Text',
          description='Where the node sits in the book file, blank where its reference is not '
                      'unique in the book'),
        F('value', 'Float',
          description="The node's value to the bank in the book's report currency at the book's "
                      'date, positive where the counterparty owes the bank, a netting set\'s being '
                      'the sum of its trades before any collateral; a premium the record holds as '
                      "due and cash dated before the book's date are not in it, settled or not - "
                      "the day's result, premiums in, is read on the P&L to now")]


class FactorRisk(Answer):
    """One point of one price factor in the consolidated risk."""
    fields = [
        F('factor', 'Text', description='The price factor'),
        F('tenor', 'Table', default=None,
          description='The coordinates of the point on the factor, absent on a factor with none '
                      'such as a spot'),
        F('value', 'Float',
          description="The change in the whole book's value per unit change of the factor at the "
                      'point, in the report currency'),
        F('level', 'Float',
          description="The factor's own level at the point: a spot, a rate, a volatility"),
        F('risk', 'Float',
          description="The change in the book's value, in the report currency, for an up move of "
                      'the factor by the step the risk is read per'),
        F('per', 'Text',
          values=['per 1%', 'per bp', 'per vol point', 'per 1% of hazard', 'per unit'],
          description='The step the risk is read per: per 1% a relative move of one percent, per bp '
                      'one basis point, per vol point one volatility point, per 1% of hazard one '
                      'percent of the hazard rate, and per unit one unit of the factor as stored')]


class QuoteRisk(Answer):
    """One market quote in the consolidated risk."""
    fields = [
        F('block', 'Text',
          description='The market prices block the quote belongs to'),
        F('quote', 'Text', description="The quote's label within its block"),
        F('value', 'Float',
          description="The change in the book's value per unit change of the quote as quoted, "
                      'through the calibration that builds the factor from it, in the report '
                      'currency'),
        F('level', 'Float', description='The quote as quoted'),
        F('risk', 'Float',
          description="The change in the book's value, in the report currency, for a move of the "
                      'quote by the step the risk is read per'),
        F('per', 'Text', values=['per vol point', 'per unit'],
          description='The step the risk is read per: per vol point for a volatility quote, per '
                      'unit of the quote as quoted for any other')]


class PairRisk(Answer):
    """One FX spot in the consolidated risk, read on its pair as the market quotes it."""
    fields = [
        F('pair', 'Text',
          description="The pair as the market quotes it, its base currency first as the market's "
                      'vol surfaces order the two, blank where none orders them'),
        F('factor', 'Text',
          description="The price factor the pair is read off, a currency priced in the book's base"),
        F('level', 'Float',
          description="The pair's spot as the market quotes it, which is how a seat reads the live "
                      "spot, the factor's own level where no pair is known"),
        F('value', 'Float',
          description="The change in the whole book's value per unit change of the level, in the "
                      'report currency'),
        F('risk', 'Float',
          description="The delta: the change in the book's value, in the report currency, for an "
                      'up move of the level by 1%'),
        F('per', 'Text', values=['per 1%'], description='The step the delta is read per'),
        F('spot_date', 'Text',
          description="The pair's spot date off the book's day, the day an accepted quote's "
                      'premium on it settles and an unwind of a trade on it settles by default, '
                      'blank where no pair is known')]


class SurfaceVega(Answer):
    """One vol surface's vega at one expiry in the consolidated risk."""
    fields = [
        F('surface', 'Text', description='The vol surface price factor'),
        F('expiry', 'Float', description='The expiry, in years from the book\'s date'),
        F('vega', 'Float',
          description="The change in the book's value, in the report currency, for every node of "
                      'the surface at the expiry moved up one vol point together')]


class PositionMark(Answer):
    """One position's share of the mark of the node that prices it."""
    fields = [
        F('deal_path', 'Text',
          description='The node of the book file that prices the position'),
        F('portfolio', 'Text',
          description="The node of the book's tree the position sits in"),
        F('agreement', 'Text',
          description='The agreement, or else the netting set, the position sits under'),
        F('quantity', 'Float',
          description="The position in units of the trade's terms as written, positive where the "
                      'bank holds the terms as written and negative where it holds the other side'),
        F('unit', 'Float',
          description="The value of one unit of the terms, the node's value shared over every "
                      'position held in it, in the report currency, blank where it has none'),
        F('value', 'Float',
          description="The position's share of the node's value, its quantity times the unit, in "
                      'the report currency, blank where the node has no value or its positions net '
                      'to nothing')]


class RiskView(Answer):
    """`GET /book/risk`: the whole book's value and first-order risk, every counterparty at once."""
    fields = [
        F('as_of', 'Text',
          description="When the risk run was computed, on the service's clock, a read answered "
                      "from a stored run keeping that run's time"),
        F('etag', 'Text',
          description="The hash of everything the risk run read, not the book file's own hash"),
        F('currency', 'Text',
          description="The book's report currency, which every value and risk of the read is "
                      'stated in'),
        F('mtm', 'Float',
          description="The book's value to the bank, the sum of the top-level nodes' values"),
        F('per_deal', 'Table', parts=DealMark,
          description="One row per top-level node of the book, each netting set and structure "
                      'once with its net value'),
        F('in_sets', 'Table', parts=DealMark,
          description="Each trade a top-level netting set holds, already inside its set's value "
                      'and never to be added to it'),
        F('per_position', 'Table', parts=PositionMark,
          description='Each position the asking seat is shown on a priced node, none where no '
                      'record is kept'),
        F('greeks', 'Table', parts=FactorRisk,
          description="The book's first-order sensitivity to each point of each price factor"),
        F('quotes', 'Table', parts=QuoteRisk,
          description="The book's first-order sensitivity to each market quote its factors are "
                      'built from'),
        F('quoted', 'Table',
          description='The price factors the quotes stand for, whose sensitivities are among the '
                      "greeks too and are never added to the quotes' sensitivities"),
        F('quote_note', 'Text',
          description='Why some quote blocks were read on their factors rather than their quotes, '
                      'blank where every block reached the risk'),
        F('pairs', 'Table', parts=PairRisk,
          description='Each FX spot the book is sensitive to, on its pair as the market quotes it'),
        F('vegas', 'Table', parts=SurfaceVega,
          description='Each vol surface on moneyness and expiry, its vega at each expiry')]


class SpineBlock(Answer):
    """`GET /book/status`'s `spine`: the record's head, paper and close state; blank on a desk
    keeping no record."""
    fields = [
        F('head', 'Text',
          description="The hash of the record's head fact"),
        F('head_lsn', 'Integer',
          description="The record's position now, which a client reads the record's strip past"),
        F('paper', 'Integer',
          description="The record's position of the last declaration of a legal entity or an "
                      'agreement standing, zero where none stands'),
        F('uncarried', 'Text',
          description="Where the book's day was moved past the day after the record last carried "
                      'its unpaid money, the days never carried and what a seat does about them, '
                      'blank otherwise'),
        F('close', 'Container',
          description='The official close the profit and loss reads', parts=[
              F('market', 'Text',
                description="The market the desk's tiers policy designates for the profit and "
                            'loss, blank where it designates none'),
              F('stands', 'Bool',
                description='Whether an official close is declared on that market'),
              F('marked', 'Bool',
                description="Whether the book is marked on that market for its own day, which a "
                            "P&L ending on that day reads: false until that day's close is "
                            'declared on it and the book is then marked'),
              F('owes', 'Bool',
                description="Whether the close standing for the book's own day waits on its "
                            'marks: none stand on that close and the book holds something or '
                            'traded since its last marks, a book holding nothing owing none'),
              F('tolerance', 'Bool',
                description='Whether the tolerance policy names an epsilon for the profit and '
                            'loss, within which a window and the sum of its days are held equal, '
                            'the last bit where it names none')])]


#: Where a ticket stands, the words a position's tickets and its own status are read in.
TICKET_STATES = ['unticketed', 'approved', 'rejected', 'pending']


class Ticket(Answer):
    """One clip of a position under the ticket that last booked it - a fill's, or a restrike's."""
    fields = [
        F('ticket', 'Text',
          description="The hash of the book's plan once the trade landed with the trade's own "
                      'fields, which an approval signs, blank where the trade was filed with none'),
        F('tier', 'Text',
          description="The approval tier the ticket fell in, named by the desk's tiers policy, "
                      'blank where no tiers policy routed it'),
        F('fell_past', 'Table',
          description='One sentence per check an earlier tier failed the ticket on, empty where '
                      'it fell in the first tier and blank where no tier routed it'),
        F('size', 'Container',
          description="The ticket's size in the currency of the last cap on its route, whether or "
                      "not it broke the cap: its largest amount crossed at the book's spots and "
                      "times its quantity (an FX trade's either side, a strip's times its fixings "
                      "still to come, a quote's never below the notional it was struck on), blank "
                      'where no tier caps a notional'),
        F('lsn', 'Integer',
          description="The record's position of the fill or restrike that ticketed this clip"),
        F('actor', 'Text',
          description='The seat that filed that fill or restrike, the booker a second seat signs '
                      'after'),
        F('at', 'Text',
          description='When that fill or restrike is true: the time it states, else the time the '
                      'record took it'),
        F('quantity', 'Float',
          description="The clip's quantity in units of the terms the position now stands in, "
                      'positive where the bank holds the terms as written'),
        F('instrument', 'Text',
          description="The address of the terms the clip was first filled under, which a "
                      "restrike leaves behind the position's own"),
        F('execution_reference', 'Text',
          description='The execution identifier the fill was booked with, the quote identifier '
                      'where a quote was accepted'),
        F('fill', 'Integer',
          description="The record's position of the clip's first fill, which a restrike never "
                      'moves'),
        F('status', 'Text', values=TICKET_STATES,
          description='Where the ticket stands: unticketed, no tiers policy stood when it landed; '
                      'approved, the last verdict counted signs it; rejected, the last verdict '
                      'counted refuses it and the trade still stands; pending, no verdict counts '
                      'yet, the booker\'s own never counting under four eyes'),
        F('does', 'Text', values=list(spine.DOES),
          description='What the ticket does to the position: books it where nothing was held '
                      'before its clip, adds to it, reduces it, closes it out to nothing, or '
                      'restrikes it onto other terms'),
        F('waits_on', 'Text',
          description='Who the ticket waits on, in the words of its tier, blank unless it is '
                      'pending'),
        F('confirmation', 'Container', parts=spine.Confirmation,
          description="Where the clip's confirmation with its counterparty stands")]


class Position(Answer):
    """One position the record holds - an instrument, under an agreement, in a portfolio - and
    where the book file holds it."""
    fields = [
        F('instrument', 'Text',
          description="The address of the trade's terms as they stand, which a restrike moves"),
        F('agreement', 'Text',
          description='The agreement the fills named, else the reference of the netting set the '
                      'trade sat under'),
        F('portfolio', 'Text',
          description="The node of the book's tree the position sits in, blank where the fill "
                      'named none and no book was named'),
        F('book', 'Text',
          description='The book the opening fill was filed under, blank where it named none'),
        F('counterparty', 'Text',
          description='The legal entity the latest fill on the position named'),
        F('quantity', 'Float',
          description="The bank's net position in units of the terms as written, the sum of its "
                      'fills, positive where it holds the terms as written - their own buy or '
                      'sell included - and negative where it holds the other side'),
        F('clips', 'Integer',
          description='How many fills are netted into the position'),
        F('amended_to', 'Text',
          description='The terms the position was restruck onto, blank where it was not'),
        F('first_lsn', 'Integer',
          description="The record's position of the fill or restrike that opened the position"),
        F('last_lsn', 'Integer',
          description="The record's position of the last fill or restrike that moved it"),
        F('first_fill', 'Container', description='The fill that opened the position, carried '
                                                 'through every restrike', parts=[
            F('lsn', 'Integer',
              description="The record's position of that fill"),
            F('actor', 'Text', description='The seat that filed it'),
            F('at', 'Text',
              description='When it is true: the time it states, else the time the record took '
                          'it')]),
        F('tickets', 'Table', parts=Ticket,
          description='One entry per clip, under the ticket that last booked it'),
        F('status', 'Text', values=[spine.CLOSED] + TICKET_STATES,
          description='closed where the position holds nothing, its fills netted to none; else '
                      "where its tickets stand, the first of rejected, pending, approved and "
                      'unticketed any of them reads, which is workflow and moves no number: a '
                      'pending trade prices all the same'),
        F('pending', 'Float',
          description='The quantity of the clips whose tickets are pending, in units of the terms '
                      'as written'),
        F('confirmation', 'Container', parts=spine.Confirmation,
          description="Where the position's confirmations stand, the first of disputed, "
                      'unconfirmed and confirmed its clips read'),
        F('judged_at', 'Text',
          description="The deepest node of the book's tree holding every position in the "
                      'instrument, where a restrike, an election or a delete of it is judged, '
                      'blank where none is held'),
        F('expired', 'Date',
          description="The day the trade expired, as of the book's date, blank where it has not"),
        F('settles', 'Date',
          description="The last day an expired trade still pays on after the book's date, until "
                      'which it stands, blank where it has not expired'),
        F('deal_paths', 'Table',
          description="Where the book file holds the terms under the position's netting set, the "
                      'first priced at the net and empty where the file does not hold them'),
        F('reference', 'Text',
          description="The trade's reference where the book file holds it, blank where it does not"),
        F('object', 'Text',
          description="The trade's type where the book file holds it, blank where it does not")]


class PositionsView(Answer):
    """`GET /book/positions`: the positions standing at the record's head."""
    fields = [F('positions', 'Table', parts=Position,
                description='Every position standing as the record now stands that the asking '
                            'seat is shown, an expired one until its last payment')]


class Moved(Answer):
    """One term a restrike or a restatement moved (`moved_fields`), or one legal entity's credit
    limit a filing of the limits moved, set or withdrew (`limits_restated`), on a line of the
    record's strip (`ActivityRow`), an agreement (`Agreement`) or a declaration's answer."""
    fields = [
        F('field', 'Text',
          description='The term that moved, one inside a container named by its path through it, '
                      'or the legal entity whose credit limit moved'),
        F('was', 'Text',
          description='What the term read before, as the book file writes it, its declared default '
                      'where it was not stated, or the limit before, blank where none was set'),
        F('became', 'Text',
          description='What the term reads after, as the book file writes it, its declared default '
                      'where it is not stated, or the limit after, blank where it was withdrawn'),
        F('leg', 'Text', default=None,
          description="The place of the structure's leg the term is on, as a deal path below the "
                      "structure's own, blank for a term of the structure itself")]


class ActivityRow(Answer):
    """One line of the record's strip: an event's envelope and what the service tells of it."""
    fields = [
        F('lsn', 'Integer', description="The event's position in the record"),
        F('record_time', 'Text',
          description='When the record took the event, on its writer\'s clock in UTC'),
        F('effective_time', 'Text',
          description='When the fact is true, as its filer stated it, blank where it states none '
                      'and is true when recorded'),
        F('actor', 'Text',
          description='The seat the event is filed under, writer for what the record says in its '
                      'own voice'),
        F('event_type', 'Text',
          description="The kind of fact, one of the record's acts, each explained where the "
                      'documentation says what a seat may do'),
        F('book', 'Text',
          description='The book the event names, blank for a fact of the whole firm'),
        F('summary', 'Text',
          description="What the event is about, in one sentence, a priced booking's saying who "
                      'pays whom its quantity at its price, in the currency it was stated in'),
        F('by', 'Text',
          description='Who did it: the filing seat, the refused seat on a refusal, or the tier on '
                      'an approval the record gave itself'),
        F('deal_path', 'Text',
          description="Where the book file holds the trade's terms as they stand now, blank where "
                      'the event is about no trade or the file does not hold it'),
        F('agreement', 'Text',
          description='The agreement the event is about or the trade sits under, blank where it '
                      'names none'),
        F('entity', 'Text',
          description='The legal entity a declaration of an entity or an agreement is about, blank '
                      'on every other event'),
        F('changed', 'Table', parts=Moved,
          description='On a restrike or a restatement of an agreement each term it moved, and on a '
                      "filing of the credit limits each entity's limit it moved, set or withdrew, "
                      'blank on any other event')]


class ActivityPage(Answer):
    """`GET /book/activity`: one page of the record's strip."""
    fields = [
        F('lsn', 'Integer',
          description="The position the next page is asked from, the last line's, or the "
                      "record's latest where the page has none"),
        F('rows', 'Table', parts=ActivityRow,
          description='The events of the page, oldest first')]


#: What a movement of money settles, and so what its subject names.
MOVEMENT_KIND = F(
    'kind', 'Text', values=['payment', 'premium', 'fee', 'collateral', 'margin'],
    description="What the money settles: payment, a diary row's payment; premium, a fill's "
                'consideration; fee, a cost of a trade no diary row announces; collateral, the '
                "balance an agreement's call reads; margin, a balance beside it no call reads")


#: What a movement of money is about, by its kind.
MOVEMENT_SUBJECT = F(
    'subject', 'Text',
    description="What the movement settles: a diary row's settlement address for a payment or "
                "premium, a trade's address for a fee, an agreement for collateral or margin")


#: The asset a movement of money is in.
MOVEMENT_ASSET = F('asset', 'Text',
                   description='The currency or security the amount is in')


class Movement(Answer):
    """One movement of money a settlement filed on the record, a restatement standing in place of
    the one it corrects."""
    fields = [
        F('reference', 'Text',
          description="The settlement system's own reference for the movement, under which a "
                      'restatement corrects it'),
        MOVEMENT_SUBJECT, MOVEMENT_KIND, MOVEMENT_ASSET,
        F('amount', 'Float',
          description='The amount moved in the asset, positive where the bank received it and '
                      'negative where it paid or posted it'),
        F('agreement', 'Text',
          description='The agreement the money moved under: the one a payment names, the one '
                      'collateral or margin is held under, blank where none is named'),
        F('actor', 'Text', description='The seat that filed the movement'),
        F('book', 'Text', description='The book the movement is filed under'),
        F('supersedes_lsn', 'Integer',
          description="The record's position of the filing under the same reference this one "
                      'corrects, blank on the first'),
        F('effective_time', 'Text',
          description='The value date the money moved on, as an instant at midnight UTC'),
        F('lsn', 'Integer', description="The record's position of the filing")]


class Balance(Answer):
    """What the movements of one kind, subject and asset sum to."""
    fields = [
        MOVEMENT_KIND, MOVEMENT_SUBJECT, MOVEMENT_ASSET,
        F('amount', 'Float',
          description="The sum of the movements in the asset, positive where the bank holds it "
                      'net and negative where it has paid or posted it net'),
        F('movements', 'Integer', description='How many movements are summed')]


class CashView(Answer):
    """`GET /book/cash`: the money the record's settlements moved."""
    fields = [
        F('movements', 'Table', parts=Movement,
          description='Every movement standing whose value date is on or before the day asked, '
                      'of the books the asking seat is shown'),
        F('balances', 'Table', parts=Balance,
          description='What those movements sum to per kind, subject and asset'),
        F('date', 'Date',
          description='The day the movements are read to, blank where every one is read')]


class MarkedDay(Answer):
    """One day the book is marked on, in the list of them (`MarkedDays`)."""
    fields = [
        F('day', 'Date', description='The day of the close marked'),
        F('lsn', 'Integer',
          description="The record's position the book was read at for that day's marks")]


class MarkedDays(Answer):
    """`GET /book/marks`: the days the book is marked on, which a P&L runs between."""
    fields = [
        F('market', 'Text',
          description='The market the desk designates for the P&L, whose closes the marks value '
                      'the book on'),
        F('days', 'Table', parts=MarkedDay, description='Every marked day, oldest first')]


#: What the end of a P&L read naming none is, which its `live` flag declares and its answer leads
#: with.
LIVE_END = ('the book as it stands now, on the live market, valued now and recorded nowhere, no '
            'close of its day declared or marked under it')


class PnlMarks(Answer):
    """One end of a P&L's window: the marks it reads, or the book as it stands."""
    fields = [
        F('day', 'Date', default=None,
          description="The day of the close the marks value the book on, the book's own date at a "
                      "live end, absent at the book's beginning"),
        F('lsn', 'Integer',
          description="The record's position the book was read at for the marks, its latest at a "
                      "live end, and 0, before every fact, at the book's beginning"),
        F('values_hash', 'Text', default=None,
          description='The hash of the official close values the marks stand on, absent at a '
                      "live end and at the book's beginning"),
        F('job', 'Text', default=None,
          description="The address of the marks' job on the record, absent at a live end and at "
                      "the book's beginning"),
        F('result', 'Text', default=None,
          description="The address of the marks' result on the record, absent at a live end and "
                      "at the book's beginning"),
        F('live', 'Text', default=None, values=[True],
          description='True where the end is {}'.format(LIVE_END)),
        F('beginning', 'Text', default=None, values=[True],
          description='True where the window starts since the book began, no marks standing '
                      'before its end: before its first fill the book held nothing and was worth '
                      'nothing, so every fill, premium, payment and fee since is in the window')]


class PnlView(Answer):
    """`GET /book/pnl`: what the book made between two marks, per position and in total."""
    fields = [
        F('note', 'Text', default=None,
          description="What the window ends on where the read names no end, which the answer "
                      'leads with, blank where it ends on marks'),
        F('currency', 'Text',
          description="The reporting currency of the start's marks, which every figure is "
                      'stated in'),
        F('start', 'Container', parts=PnlMarks,
          description="The marks the window starts on, or the book's beginning where none stand "
                      'before its end'),
        F('end', 'Container', parts=PnlMarks,
          description='The marks the window ends on, or the book as it stands'),
        F('scope', 'Container', description='What the read is narrowed to', parts=[
            F('portfolio', 'Text',
              description="The node of the book's tree read, the whole book where none was "
                          'asked'),
            F('agreement', 'Text',
              description='The agreement read, blank where none was asked'),
            F('clients', 'Table',
              description='The legal entity asked and every entity under it, blank where none '
                          'was asked'),
            F('sight', 'Container',
              description="The nodes the reading seat is shown, by grant, blank where nothing "
                          'narrows it')]),
        F('rows', 'Table', parts=spine.PnlRow,
          description='One row per position in the scope that was held, traded or moved money '
                      'in the window'),
        F('total', 'Container', parts=spine.PNL_FIGURES,
          description="Each figure summed over the rows, blank where any row's is not known"),
        F('complete', 'Bool',
          description='True where every figure but the new-deal split is known and nothing is '
                      'unknown'),
        F('unknown', 'Table', parts=spine.Unknown,
          description='Each number nobody can know, named rather than read as zero'),
        F('breaks', 'Table', parts=spine.Break,
          description='Each settlement that moved another amount than the payment it settles '
                      'determines, which the P&L books as determined'),
        F('realised_method', 'Text', values=['average cost'],
          description='How the realised part is read, at average cost'),
        F('explain', 'Container', default=None, parts=spine.Explain,
          description='Why the positions held at the start made what they made, where it is '
                      'asked')]


class CollateralView(Answer):
    """`GET /book/collateral`: the call of each collateralised agreement on a marked close."""
    fields = [
        F('date', 'Date', description='The marked day the calls are read on'),
        F('marks', 'Integer',
          description="The record's position the book was read at for that day's marks"),
        F('lsn', 'Integer',
          description="The record's position the movements and agreements were read at"),
        F('calls', 'Table', parts=spine.CollateralCall,
          description='One call per collateralised agreement the asking seat is shown')]


#: Which way a set's collateral moves, by whether the bank receives it and whether it posts it.
MOVES = {(True, True): 'both ways', (True, False): 'only the client posts',
         (False, True): 'only the bank posts', (False, False): 'neither party posts'}


#: Who filed a declaration standing on the record, when it is true and where it stands.
DECLARED_BY = [
    F('actor', 'Text',
      description='The seat that filed the declaration standing'),
    F('effective_time', 'Text',
      description='When the declaration is true, as its filer stated it, blank where it states '
                  'none and is true when recorded'),
    F('lsn', 'Integer',
      description="The record's position of the declaration standing")]


#: Where the record filed a declaration a verb answers for (`recorded_at`).
RECORDED = F('recorded', 'Container', description='Where the record filed the declaration',
             parts=[F('lsn', 'Integer', description="The declaration's position in the record")])


class Entity(Answer):
    """One legal entity the record declares the book trades with."""
    fields = [
        F('entity', 'Text',
          description="The entity's identifier, as the deployment's legal system knows it"),
        F('name', 'Text', description="The entity's name"),
        F('parent', 'Text',
          description='The entity it is grouped under, whose credit limit it draws on, blank where '
                      'none is declared')] + DECLARED_BY


class EntitiesView(Answer):
    """`GET /book/entities`: the record's legal entities."""
    fields = [F('entities', 'Table', parts=Entity,
                description='Every legal entity the record declares, as its latest declaration '
                            'states it')]


class Agreement(Answer):
    """One agreement the record declares with a legal entity, its terms a netting set's."""
    fields = [
        F('agreement', 'Text',
          description="The agreement's identifier, which is also the reference of the netting set "
                      'its terms are'),
        F('entity', 'Text',
          description='The legal entity the agreement is with, its counterparty'),
        F('kind', 'Text',
          description='The kind of document, as its declarer named it'),
        F('terms', 'Container',
          description="The netting set's terms as declared, which never hold a balance or a "
                      'holding'),
        F('terms_hash', 'Text',
          description='The address the terms are stored under in the record'),
        F('supersedes_lsn', 'Integer',
          description="The record's position of the declaration this one restated, blank on the "
                      'first'),
        F('changed', 'Table', parts=Moved,
          description='Each term the declaration standing moved of the one it restated, blank on '
                      'the first')] + DECLARED_BY + [
        F('collateralized', 'Bool',
          description='True where the terms collateralise the netting set, as a run reads them'),
        F('balance_currency', 'Text',
          description='The currency the terms keep the collateral balance in, blank where they '
                      'collateralise nothing'),
        F('moves', 'Text', values=list(MOVES.values()),
          description='Which way collateral moves under the terms, a threshold at a level no value '
                      'reaches closing its side - a one-way annex - blank where they collateralise '
                      'nothing'),
        F('lacks', 'Table',
          description="The price factors the terms name that the served book's market holds no "
                      "block for, blank where no book is served or the book's calculation would "
                      'not work them out')]


class AgreementsView(Answer):
    """`GET /book/agreements`: the record's agreements, and what paper never states."""
    fields = [
        F('agreements', 'Table', parts=Agreement,
          description='Every agreement the record declares, as its latest declaration states it'),
        F('settlement_state', 'Container',
          description="What a netting set's terms carry that is settlement and never paper, "
                      'which a declaration of the terms leaves out', parts=[
            F('fields', 'Table',
              description="The netting set's fields that are settlement state"),
            F('collateral_columns', 'Table',
              description="The columns of the set's collateral tables that are settlement "
                          'state')]),
        F('filled', 'Container',
          description="The terms the service fills from an agreement's declaration, each by its "
                      'path through the set and the part of the declaration it is filled from, '
                      'which paper need not state'),
        F('lacks_refused', 'Table',
          description="Why the book's calculation would not work out which price factors the "
                      "agreements' terms lack, in its words, blank where it did or no book is "
                      'served')]


class AgreementDeclared(Answer):
    """`POST /book/agreements`: an agreement declared or restated, and what a restatement moved."""
    fields = [
        RECORDED,
        F('agreement', 'Text', description="The agreement's identifier"),
        F('terms', 'Text', description='The address the terms are stored under in the record'),
        F('changed', 'Table', parts=Moved,
          description='Each term the declaration moved of the terms in force, none on a first '
                      'declaration')]


class TermsMoved(Answer):
    """`POST /book/agreements/moved`: what restating an agreement as a set of terms would move."""
    fields = [
        F('changed', 'Table', parts=Moved,
          description='Each term filing the terms would move of the agreement in force, blank '
                      'where the record declares no such agreement')]


class LimitsDeclared(Answer):
    """`POST /book/limits`: the credit limits declared, and what the filing moved."""
    fields = [
        RECORDED,
        F('blob', 'Text', description='The address the declared document is stored under'),
        F('changed', 'Table', parts=Moved,
          description="Each legal entity's limit the document moved, newly set or withdrew by "
                      'leaving it out, of the limits in force before it')]


class DeclaredLimits(Answer):
    """`GET /book/limits`: the credit limits policy in force, as declared."""
    fields = [
        F('limits', 'Container',
          description="Each legal entity's credit limit, its amount and currency, blank where no "
                      'limits policy is declared'),
        F('blob', 'Text',
          description='The address the declared document is stored under in the record, blank '
                      'where none is declared'),
        F('lsn', 'Integer',
          description="The record's position of the declaration in force, blank where none is "
                      'declared')]


class DiaryRow(Answer):
    """One row of the book's diary (`announced`): a payment, premium, fixing, barrier day or
    expiry a deal announces, with what the record answers of it."""
    fields = [
        F('reference', 'Text',
          description="The trade's reference in the book, or in the terms the record holds for a "
                      'premium'),
        F('deal_path', 'Text',
          description='Where the book file holds the trade, blank on a premium'),
        F('netting_set', 'Text',
          description='The netting set the trade sits in, blank outside one'),
        F('instrument', 'Text',
          description='The address the record books the trade under, blank where it books none '
                      'there'),
        F('key', 'Text',
          description="The row's settlement address, which a settlement or a print filed against "
                      'it names, blank where the row has no day or no instrument'),
        F('kind', 'Text',
          values=['payment', 'premium', 'fixing', 'barrier', 'expiry', 'unreadable'],
          description='What the row is: payment, money the terms pay; premium, the consideration '
                      'of a priced fill; fixing, an index print due; barrier, a day a barrier is '
                      "watched, which no close waits on; expiry, the trade's last day; "
                      'unreadable, a deal the engine could not read'),
        F('leg', 'Text',
          description="The part of the trade the row sits on - a schedule, a payment's field, "
                      "Expiry, or a premium's execution reference - blank on an unreadable deal"),
        F('schedule_index', 'Integer',
          description="The row's position within its leg's schedule, nought on a row of its own"),
        F('due_date', 'Date',
          description='The day the row pays, fixes or expires, blank where it has none'),
        F('currency', 'Text',
          description='The currency the amount is paid in, blank on a row that moves no money'),
        F('amount', 'Float',
          description='The money the row moves, positive where the bank receives it and negative '
                      'where it pays, in the currency named, blank where the terms do not fix it '
                      'yet'),
        F('determined', 'Bool',
          description='True where the amount is known now, false where a fixing or a payoff still '
                      'decides it'),
        F('notional', 'Float',
          description='The nominal a schedule pays on that day, signed as the amount, blank on any '
                      'other row'),
        F('index', 'Text',
          description='The price factor a fixing or a barrier observes, blank on any other row'),
        F('observed', 'Float',
          description='The level of the index on the day, as the terms or the print in force '
                      'state it, blank where none is known'),
        F('source', 'Text',
          description="The administrator whose print on the record covers the fixing, blank where "
                      'none does'),
        F('needs', 'Text', values=['election'],
          description='election where an expiry vests a choice nobody has elected, blank otherwise'),
        F('reason', 'Text',
          description='Why the row cannot be worked: the deal is unreadable, the premium has no '
                      'day, or no fixings policy orders a source for its index, blank otherwise'),
        F('state', 'Text',
          description='Where the row stands: due, waiting on its day or fact; observed, a fixing '
                      'or barrier with a level; expired, a deal past its last day; unreadable; '
                      'settled, what was filed against its settlement address settles it; or the '
                      'status a settlement filed'),
        F('agreement', 'Text', default=None,
          description='The agreement the trade sits under, where the record declares its netting '
                      'set as one, on a desk keeping a record alone'),
        F('settled', 'Float', default=None,
          description='On a payment or premium paid in part, the money settled against it so far, '
                      'in its currency and signed as its amount'),
        F('outstanding', 'Float', default=None,
          description='What a payment or premium still owes, in its currency and signed as its '
                      'amount, on a row paid in part and on every row a close names unsettled'),
        F('age', 'Integer', default=None,
          description='On a row a close names unsettled, how many days past its due date it is on '
                      'the day the close is asked about'),
        F('held', 'Container', default=None, parts=spine.Hold,
          description='On a payment or premium the bank pays under an agreement a hold stands on, '
                      'the hold, which keeps it out of the settlement file'),
        F('direction', 'Text', default=None, values=['receives', 'pays'],
          description='On a row moving money, who pays whom: receives, the client pays the bank; '
                      'pays, the bank pays the client'),
        F('counterparty', 'Text', default=None,
          description="The legal entity the trade's netting set names, blank outside one"),
        F('client', 'Text', default=None,
          description="That legal entity's declared name, else its identifier, blank outside a "
                      'netting set')]


class DiaryView(Answer):
    """`GET /book/diary`: the book's own schedule as rows."""
    fields = [
        F('as_of', 'Text',
          description="When the diary was built, on the service's clock, while what the record "
                      'answers of each row is as of this read'),
        F('etag', 'Text',
          description="The hash of what the schedules are read off: the trades, the book's date "
                      'and currency, and the calendar'),
        F('result_id', 'Text',
          description='The identifier the built diary is filed under'),
        F('rows', 'Table', parts=DiaryRow,
          description='The rows of the trades the asking seat is shown, by due day')]


class WorkRow(Answer):
    """One row of the worklist: what waits, and the fact that clears it."""
    fields = [
        F('kind', 'Text',
          values=['pending', 'payment', 'premium', 'unconfirmed', 'disputed', 'call', 'unmarked',
                  'fixing', 'expiry', 'unreadable', 'rejected'],
          description='What waits: pending, a ticket waiting on a second seat; payment or premium, '
                      'money due and not settled; unconfirmed, a fill nobody has confirmed; '
                      'disputed, a fill whose confirmation its counterparty disputes; call, a '
                      'collateral call; unmarked, a close not yet marked; fixing, an index print '
                      'due that no declared source printed; expiry, a choice due that nobody '
                      'elected; unreadable, a deal the engine could not read; rejected, a rejected '
                      'trade still standing'),
        F('what', 'Text', description='What waits, in a sentence'),
        F('key', 'Text',
          description="What the fact that clears the row is filed against - a ticket, a payment's "
                      "or a fixing's settlement address, a fill, an agreement or a day - blank "
                      'where the row has none, a deal nobody can read among them'),
        F('lsn', 'Integer',
          description="The record's position of what the row is about - the fill, the marks or "
                      "the close - blank on a payment and on what a close waits on"),
        F('since', 'Text',
          description='Since when it waits: the booking on a ticket or fill, the due day on a '
                      'payment and on what a close waits on, the marked day on a call, the day of '
                      'the close unmarked, blank on a deal nobody can read'),
        F('client', 'Text', default=None,
          description="The counterparty's declared name, else its identifier, on a trade's row"),
        F('agreement', 'Text', default=None,
          description='The agreement the trade or payment sits under'),
        F('booker', 'Text', default=None,
          description='The seat that booked the trade, on a trade\'s row'),
        F('reference', 'Text', default=None,
          description="The trade's reference, on a trade's row"),
        F('deal_path', 'Text', default=None,
          description="Where the book file holds the trade, on a trade's row, blank where it does "
                      'not'),
        F('price', 'Float', default=None,
          description='The price per unit the fill was booked at, in its currency, on a pending '
                      'ticket, blank on a restrike'),
        F('currency', 'Text', default=None,
          description="The currency of the row's price or amount"),
        F('amount', 'Float', default=None,
          description='On a payment what is still owed of it, positive where the bank receives it; '
                      "on a call what the close of the book's day calls, the collateral held as "
                      'of that day, positive where the bank calls; blank where it is not known'),
        F('age', 'Integer', default=None,
          description="On a payment, how many days past its due date it is on the book's day"),
        F('held', 'Container', default=None, parts=spine.Hold,
          description='On a payment the bank pays under an agreement a hold stands on, the hold, '
                      'which keeps it out of the settlement file'),
        F('tier', 'Text', default=None,
          description='The approval tier a pending ticket fell in'),
        F('fell_past', 'Table', default=None,
          description="One sentence per check an earlier tier failed a pending ticket on, empty "
                      'where it fell in the first and blank where no tier routed it'),
        F('size', 'Container', default=None,
          description="A pending ticket's size in the currency of the last cap on its route: its "
                      "largest amount crossed at the book's spots and times its quantity (an FX "
                      "trade's either side, a strip's times its fixings still to come, a quote's "
                      'never below the notional it was struck on), blank where no tier caps a '
                      'notional'),
        F('waits_on', 'Text', default=None,
          description='Who a pending ticket waits on, in the words of its tier'),
        F('does', 'Text', default=None,
          description='What a pending ticket does, off its own fact: books a new trade, adds to, '
                      'reduces or closes out the trade and what is then held, or restrikes it'),
        F('pays', 'Text', default=None,
          description="On a pending ticket whose fill moves money, who pays whom how much and on "
                      'which day, off its own quantity, price and value date'),
        F('changed', 'Table', parts=Moved, default=None,
          description="On a pending restrike, each field it moves with its value as written "
                      "before and after, blank where this box's store lacks either terms"),
        F('may', 'Text',
          description='Blank where the asking seat may perform the act that clears the row where '
                      'the record judges it, else why not: that this seat does not do it and the '
                      'grant a seat that does holds there, and on a pending ticket after that its '
                      "tier's four eyes"),
        F('reason', 'Text', default=None,
          description="On a disputed fill, why its counterparty disputes the confirmation, as the "
                      'seat filing the dispute stated it'),
        F('unknown', 'Table', default=None, parts=spine.Unknown,
          description='On a call, what the call cannot know'),
        F('settles_as', 'Table', default=None,
          description='On a call, the kinds of movement the call may be settled as')]


class ListDeclared(Answer):
    """One list of the worklist as the service declares it (`WORKLIST`)."""
    fields = [
        F('name', 'Text', description='The list, as the answer files its rows under it'),
        F('acts', 'Table',
          description='The acts that clear a row of the list, the first the one whether the seat '
                      'asking clears a row is judged on'),
        F('title', 'Text', description='What a screen heads the list with'),
        F('noun', 'Text', description='What a screen calls one row of the list where it counts them'),
        F('words', 'Text', description='What a screen says of the rows it counts')]


class WorklistView(Answer):
    """`GET /book/worklist`: eight lists of what waits on somebody that the seat asking is shown,
    each read off what stands and each row saying whether it waits on this seat, and how each list
    is declared."""
    fields = [
        F('date', 'Date', description="The book's date the lists are read on"),
        F('as_of', 'Text',
          description="When the lists were read, on the service's clock, which a row's wait since "
                      'its booking is measured to'),
        F('seat', 'Text',
          description='The seat the lists are read for, blank where none was named and they are '
                      'what waits on anyone'),
        F('counts', 'Container',
          description='How many rows of each list wait on the asking seat, each one it may clear, '
                      'counted before the list is cut to its newest 200'),
        F('lists', 'Table', parts=ListDeclared,
          description='Each list of what waits on a seat, in the order a screen reads them, with '
                      'the acts that clear a row of it and the words a screen heads and counts it '
                      'in'),
        F('pending', 'Table', parts=WorkRow,
          description='Tickets waiting on a second seat that the asking seat is shown, each saying '
                      'whether it may sign it'),
        F('payments', 'Table', parts=WorkRow,
          description="Payments and premiums due by the book's date with no settlement filed"),
        F('unconfirmed', 'Table', parts=WorkRow,
          description='Fills nobody has confirmed or disputed since their ticket'),
        F('disputed', 'Table', parts=WorkRow,
          description='Fills whose confirmation the counterparty disputes, each with its reason'),
        F('calls', 'Table', parts=WorkRow,
          description="Collateral calls on the book's day's marks, and calls nobody can work out, "
                      "of the agreements whose positions sit where the asking seat holds the grant "
                      'recording collateral demands'),
        F('unmarked', 'Table', parts=WorkRow,
          description='Closes declared on the designated market that wait on the marks of a book '
                      'holding something or trading since its last marks, none standing on them'),
        F('outstanding', 'Table', parts=WorkRow,
          description="What a close of the book's day waits on, the rows its check names "
                      'outstanding: a fixing due with no print from a declared source, a choice '
                      'due that nobody elected and a deal nobody can read, each cleared by its own '
                      'act'),
        F('rejected', 'Table', parts=WorkRow,
          description='Rejected trades still standing')]


class SeatView(Answer):
    """`GET /book/seat`: what the seat asking may do, and at which nodes."""
    fields = [
        F('seat', 'Text',
          description="The seat this request's acts are filed under"),
        F('verbs', 'Container',
          description='For each grant a capabilities document names, the nodes of the book the '
                      'seat holds it at, each reaching every node under it, `*` where it holds it '
                      'over the firm - every node and the firm\'s own facts - and empty where it '
                      'holds it nowhere; every grant at `*` while no capabilities policy is in '
                      'force'),
        F('capabilities', 'Text',
          description='That no capabilities policy is in force, so no seat is held to one and '
                      'every seat may perform every act at every node, blank once one is '
                      'declared'),
        F('demands', 'Container',
          description='Each act the record files and the grant it demands under the capabilities '
                      'document in force'),
        F('firm', 'Table',
          description='The acts the record judges at the firm whatever node performs them'),
        F('may', 'Container',
          description='For each act, run and market write at each node, blank where the seat may '
                      'perform it there and else what it may not do there and who may'),
        F('sees', 'Table',
          description="The nodes whose positions the seat is shown, blank where it is shown the "
                      'whole book'),
        F('ungranted', 'Table',
          description='To a seat that may declare who may do what, each act clearing a list of '
                      'the worklist that no grant of the capabilities policy in force reaches '
                      'where the record judges it, so nobody clears it; empty to any other seat '
                      'and while no capabilities policy is in force')]


class CloseVerdict(Answer):
    """`GET /book/close/check`: whether a close on a day is legal, the diary rows it waits on and
    the money due by it that is not settled (`close_verdict`), and the close standing for it."""
    fields = [
        F('date', 'Date', description='The day a close is asked about'),
        F('market', 'Text',
          description='The market a close of the day is declared on, the one the desk designates '
                      'for the P&L and official where it designates none'),
        F('legal', 'Bool',
          description='True where nothing is outstanding, no day stands uncarried, and a close may '
                      'be declared on the day'),
        F('due', 'Integer',
          description='How many diary rows of any kind and state fall due on or before the day'),
        F('outstanding', 'Table', parts=DiaryRow,
          description='The diary rows the close waits on: an unreadable deal on every day, a '
                      'fixing due with no print from a declared source, and an expiry due whose '
                      'choice nobody has elected'),
        F('unsettled', 'Table', parts=DiaryRow,
          description='Every payment and premium due by the day that is not settled, each with '
                      'what is outstanding and its age, which holds no close and which the close '
                      'carries until the money moves'),
        F('uncarried', 'Text',
          description="The days the record never carried the book's unpaid money over and what a "
                      'seat does about them, as the record block of the status says it, which hold '
                      'every close until they are carried, blank where none stand'),
        F('close', 'Integer',
          description="The record's position of the close standing for the day on that market, "
                      'the latest where the day was declared again, blank where none stands'),
        F('marked', 'Bool',
          description='Whether marks stand for the day on that market'),
        F('owes', 'Bool',
          description='Whether the close standing for the day waits on its marks: none stand on '
                      'it and the book holds something or traded since its last marks, a book '
                      'holding nothing owing none')]


class SettlementFile(Answer):
    """`POST /book/settlements`: the payments and premiums one day's settlement file instructs."""
    fields = [
        F('values_hash', 'Text',
          description='The hash of the market values the file was struck on, the board standing '
                      'on the market the desk designates for the export'),
        F('due_before', 'Date',
          description='The day the file is struck for, every row it instructs due on or before it'),
        F('totals', 'Container',
          description='What the rows instruct summed in each currency, positive where the bank '
                      'receives net'),
        F('rows', 'Table', parts=spine.SettlementRow,
          description='Every payment and premium due by the day that is not settled and not held, '
                      'each at what it still owes'),
        F('held', 'Table', parts=spine.SettlementRow,
          description='Every payment and premium due by the day that the bank pays under an '
                      'agreement a hold stands on, each with its hold, which the file does not '
                      'instruct and no total counts'),
        F('count', 'Integer', description='How many rows the file instructs'),
        F('market', 'Container',
          description='The market name the file was resolved under and where that name stands',
          parts=[
              F('name', 'Text',
                description='The market name the desk designates for the settlement export'),
              F('values_hash', 'Text',
                description='The hash of the market values the name stands on'),
              F('lsn', 'Integer',
                description="The record's position of the declaration or close the name stands "
                            'on')])]


#: What a recalc says of each set off the status the queue answers for its content address: a run
#: of those inputs still to finish, or one filed done or failed that this recalc stands on.
RECALC_SAID = dict(
    queued='runs now: no run of these same inputs has finished',
    done='stands on an earlier run of these same inputs, nothing under it having moved: this '
         'recalc does not run it again',
    error='stands on an earlier run of these same inputs, which failed: this recalc does not run '
          'it again')


class Recalc(Answer):
    """One netting set a recalc asked for (`RecalcQueued`)."""
    fields = [
        F('reference', 'Text', description='The netting set the recalc is of'),
        F('result_id', 'Text',
          description="The identifier the set's run is filed under, the address of its inputs"),
        F('run', 'Text', values=list(dict.fromkeys(RECALC_SAID.values())),
          description='Whether the set runs now or stands on an earlier run of the same inputs, '
                      'in words')]


class RecalcQueued(Answer):
    """`POST /book/xva`: the netting sets a recalc asked for."""
    fields = [F('queued', 'Table', parts=Recalc,
                description='Each netting set the recalc asked for, in the order named, or by '
                            'reference where none is named')]


class CreditLimit(Answer):
    """One credit limit line (`limit_usage`): the limit a legal entity is held to, against the
    peak exposure of every netting set drawn on it."""
    fields = [
        F('entity', 'Text',
          description='The legal entity the limit is declared for, by the identifier the record '
                      'knows it by'),
        F('name', 'Text',
          description="The entity's declared name, blank where the record holds no declaration of "
                      'the entity'),
        F('limit', 'Container', description='The limit as the record declares it', parts=[
            F('amount', 'Float',
              description="The most exposure the entity's netting sets may draw, a positive amount "
                          "in the limit's currency"),
            F('currency', 'Text',
              description='The currency the limit is stated in')]),
        F('clients', 'Table',
          description='The entity and every entity declared under it, whose netting sets all '
                      'draw on this limit'),
        F('sets', 'Integer',
          description="How many of the netting sets drawing on the limit have a last run whose "
                      'peak is counted in the usage'),
        F('unrun', 'Integer',
          description='How many of the netting sets drawing on the limit are left out of the '
                      'usage, having no completed run or a last peak that is not a number'),
        F('stale', 'Integer',
          description='How many of the netting sets counted in the usage were last run on a book '
                      'that has moved since, each counted at the peak of that run'),
        F('usage', 'Float',
          description="The sum of each drawing set's peak potential future exposure at the "
                      'highest percentile its last run reports, a negative peak counting as '
                      "nought, in the limit's currency, blank where no peak is counted or the "
                      'peaks are in other currencies or at different percentiles'),
        F('headroom', 'Float',
          description='The limit less the usage, negative where the limit is breached, a stale '
                      "set counted at its last run's peak, blank while any drawing set is unrun "
                      'or the usage is not known; on a credit charge, the limit less the usage '
                      "with the trade, its set's peak read off the charge's run on the dates of "
                      'the set with the trade in it, so it is not the XVA view\'s headroom less '
                      'the increment'),
        F('breached', 'Bool',
          description='True where the usage exceeds the limit, blank where the usage is not known'),
        F('not_comparable', 'Text',
          description="Why no usage is stated where a set's exposure is reported in another "
                      "currency than the limit's or at another percentile than another set's, "
                      'blank where they are comparable'),
        F('usage_without', 'Float', default=None,
          description="On a credit charge, the usage without the trade asked about, its set's "
                      "peak read off the charge's run without it on the dates of the set with the "
                      "trade in it rather than off the set's row, in the limit's currency, blank "
                      'where it is not known'),
        F('breached_without', 'Bool', default=None,
          description='On a credit charge, whether the usage without the trade asked about '
                      'exceeds the limit, blank where it is not known')]


class XvaRow(Answer):
    """One netting set's row of the XVA view (`projection_entry`): what the book says the set is
    now, beside what its last run said about it."""
    fields = [
        F('reference', 'Text',
          description="The netting set's reference in the book"),
        F('deal_path', 'Text',
          description='Where the set sits in the book file, as a path of positions such as 0/2, '
                      'blank on a row whose set has left the book'),
        F('counterparty', 'Text',
          description="The legal entity the set's credit support terms name as its counterparty, "
                      'whose survival curve its credit charge is priced on, blank where they name '
                      'none'),
        F('collateralized', 'Bool',
          description="True where the set's terms collateralise it, so a run nets its exposure "
                      'against the collateral it holds'),
        F('moves', 'Text', values=list(MOVES.values()),
          description="Which way collateral moves under the set's terms, a threshold at a level no "
                      'value reaches closing its side - a one-way annex - blank where they '
                      'collateralise nothing'),
        F('trades', 'Integer',
          description='How many positions stand under the set at a quantity on the record, counted '
                      'alike for every seat reading, blank where the desk keeps no record'),
        F('waiting', 'Integer',
          description='How many positions under the set have a clip waiting on a second seat, off '
                      'their own tickets and counted alike for every seat reading, blank where the '
                      'desk keeps no record'),
        F('rejected', 'Integer',
          description='How many positions stand under the set at a quantity their tickets read '
                      'rejected, counted alike for every seat reading, blank where the desk keeps '
                      'no record'),
        F('note', 'Text',
          description='Why the row stands with no set in the book - the set has left it and the '
                      "row keeps its last run's numbers - blank on every other row"),
        F('held', 'Container',
          description="What the set's terms in the book file say the bank holds as collateral, "
                      'blank where they collateralise nothing or the set has left the book',
          parts=[
              F('currency', 'Text',
                description='The currency the terms keep the collateral balance in'),
              F('balance', 'Float',
                description='The opening collateral balance the terms state, positive where the '
                            'bank holds collateral and negative where it has posted, in that '
                            'currency')]),
        F('lacks', 'Table',
          description="The price factors the set's terms name that the book's market holds no "
                      "block for, blank where the set has left the book or the book's calculation "
                      'would not work them out'),
        F('cva', 'Float',
          description="The credit valuation adjustment of the set's last run, the expected loss on "
                      "the counterparty's default as a positive cost to the bank, in the row's "
                      "currency as of the run's day, blank unless the set's last run completed"),
        F('fva', 'Float',
          description="The funding valuation adjustment of the set's last run, funding cost less "
                      "funding benefit so that a positive number is a net cost to the bank, in the "
                      "row's currency, nought where the calculation states no funding curve"),
        F('peaks', 'Container',
          description='The largest expected positive exposure (EE) and the largest potential '
                      'future exposure at each percentile the last run reports (PFE 95 at the '
                      "95th) over its dates, each with its value in the row's currency and the "
                      'day it first falls on, blank until the set has a completed run'),
        F('after_collateral', 'Float',
          description="The expected positive exposure on the run's first day, the set's value to "
                      'the bank net of the collateral it holds and nought where the bank owes the '
                      "client, in the row's currency, blank where the set has no completed run"),
        F('currency', 'Text',
          description="The report currency of the row's run, which every amount on the row is "
                      'stated in'),
        F('as_of', 'Text',
          description="When the row's run was filed, on the service's clock, which is neither the "
                      'time of this read nor the day the run priced'),
        F('result_id', 'Text',
          description="The identifier the row's run is filed under among the desk's results"),
        F('plan_hash', 'Text',
          description="The hash of the job the run priced - the set's trades and collateral, the "
                      'calculation, and the market and date the book states over the files it '
                      'names - which a replay builds again'),
        F('values_hash', 'Text',
          description="The hash of the digests of the files the run's job names, its market data, "
                      'calendar, mapping and parameters files, which a replay reads again - not '
                      "of the market's values, so a tick or a date written to the book moves "
                      "the hash of the run's job and leaves this as it was"),
        F('seed', 'Integer',
          description="The random seed the run's calculation states, blank where it states none"),
        F('quasi_seed', 'Integer',
          description="The scramble seed of the run's quasi-random draw"),
        F('error', 'Text',
          description="The engine's own words for why the last run failed, blank unless it failed"),
        F('missing', 'Container',
          description='The price factor the last run failed for want of, and who supplies it, '
                      'blank where it failed for another reason or did not fail',
          parts=[
              F('factor', 'Text',
                description='The price factor the run could not find in the market'),
              F('status', 'Text', values=['missing'],
                description="The factor's state in the market, which is missing"),
              F('supply', 'Container',
                description="The entry of the desk's ticker vocabulary that would supply the "
                            'factor, blank where none would',
                parts=[
                    F('block', 'Text', values=['rates', 'fx_spot', 'fx_vol'],
                      description='The part of the vocabulary the entry sits in: rates for a '
                                  'curve, FX spot for an exchange rate, FX vol for a volatility '
                                  'surface'),
                    F('key', 'Text',
                      description="The entry's name, a curve's or a currency pair's"),
                    F('securities', 'Integer',
                      description='How many securities the entry names'),
                    F('verified', 'Integer',
                      description='How many of those securities the security map holds as '
                                  'verified against a terminal'),
                    F('conventions', 'Bool', default=None,
                      description="Whether a curve's entry declares the curve's conventions, "
                                  'stated on a rates entry alone')]),
              F('note', 'Text',
                description='Who supplies the factor, in a sentence')]),
        F('status', 'Text', values=['done', 'failed', 'never run'],
          description="Where the set's last close-of-business credit run stands, the one its row "
                      'holds until a recalc files another: done, its numbers stand; failed, the '
                      "engine's words say why; never run, none has been filed for the set yet, "
                      'and a recalc asked through the chat or on the XVA tab files one'),
        F('moved', 'Text',
          description="Why the row's numbers may not be the book as it stands - run on another "
                      'day, or the book written since, the job a recalc would run now hashing '
                      'other than the one this run priced however small the write - blank where '
                      'it is the job the run priced or the set never ran'),
        F('recalc', 'Container',
          description='A recalculation of the set still queued or running, blank where none is',
          parts=[
              F('result_id', 'Text',
                description='The identifier the recalculation will be filed under'),
              F('status', 'Text', values=['queued', 'running'],
                description='queued, waiting its turn; running, being priced')]),
        F('overdue', 'Container',
          description="What the set's client owes the bank past its due date on the book's day, "
                      'shown beside the exposure and the limit usage and added to neither, blank '
                      "until the book's diary has been built",
          parts=[
              F('amounts', 'Container',
                description='The money overdue in each currency, the sum the client still owes '
                            'in it, empty where nothing is'),
              F('days', 'Integer',
                description='How many days past its due date the oldest of that money is, blank '
                            'where nothing is overdue')])]


class Funding(Answer):
    """The funding curves a credit run asked now would price its funding adjustment at."""
    fields = [
        F('cost', 'Text',
          description="The curve the next credit run funds its cost at, as the desk's official "
                      'calculation states it now, blank where it states none'),
        F('benefit', 'Text',
          description="The curve the next credit run funds its benefit at, as the desk's official "
                      'calculation states it now, blank where it states none'),
        F('refused', 'Table', default=None,
          description="Why the record will not read the desk's official calculation, in its "
                      'words, where it refuses it')]


class XvaView(Answer):
    """`GET /book/xva`: the last run of each netting set, the funding the next run prices at and
    the credit limits the sets draw on."""
    fields = [
        F('as_of', 'Text',
          description="When this read was answered, on the service's clock, each row saying when "
                      'its own run was filed'),
        F('sets', 'Table', description='One row per netting set, in book order, then each set '
                                       'that has left the book', parts=XvaRow),
        F('funding', 'Container', description='The funding curves a recalculation asked now would '
                                              'price at', parts=Funding),
        F('limits', 'Table', description='One line per credit limit the record declares, none '
                                          'where it declares none or keeps no record',
          parts=CreditLimit),
        F('lacks_refused', 'Table',
          description="Why the book's calculation would not work out which price factors each "
                      "set's terms lack, in its words, blank where it did")]


#: What a credit charge says of one of its numbers: the set's number with the trade, without it
#: and the first less the second.
STEPPED = [
    F('with', 'Float',
      description="The set's number with the trade, in the charge's currency, run on the dates "
                  'of the set with the trade in it'),
    F('without', 'Float',
      description="The set's number without the trade, in the charge's currency, run on the same "
                  'dates and paths as the number with it, those of the set with the trade in it, '
                  "so it is read against that number alone and is not the set's row on the XVA "
                  "view, which runs on the set's own dates"),
    F('increment', 'Float',
      description='The number with the trade less the number without it, positive where the '
                  'trade adds to it: the charge is read as this difference')]


class Increment(Answer):
    """A credit charge, `stats.Increment` of a what-if asked for its XVA increment
    (`IncrementJob`): what a trade does to the netting set it goes into, both runs on one set of
    paths."""
    fields = [
        F('netting_set', 'Text',
          description='The netting set the trade goes into'),
        F('counterparty', 'Text',
          description="The legal entity the set's credit support terms name as its counterparty, "
                      'blank where they name none'),
        F('currency', 'Text',
          description='The report currency of the what-if, which every amount of the charge is '
                      'stated in'),
        F('paths', 'Container', description='The simulation both runs drew on', parts=[
            F('seed', 'Integer', description='The random seed both runs drew'),
            F('dates', 'Integer',
              description="How many simulation dates each run priced on, the set's and the "
                          "trade's together"),
            F('factors', 'Table',
              description='The price factors both runs simulated'),
            F('count', 'Integer', description='How many paths each run priced')]),
        F('cva', 'Container', parts=STEPPED,
          description="The set's credit valuation adjustment, a positive cost to the bank, with "
                      'the trade, without it and the increment'),
        F('fva', 'Container', parts=STEPPED,
          description="The set's funding valuation adjustment, a positive net cost to the bank, "
                      'with the trade, without it and the increment'),
        F('peaks', 'Container',
          description="The set's largest expected positive exposure (EE) and largest potential "
                      'future exposure at each percentile the runs report (PFE 95 at the 95th) '
                      "over their dates, each the peak's value and the day it first falls on with "
                      'the trade and without it, beside the increment between the two values: '
                      'both sides run on the dates of the set with the trade in it, so the side '
                      "without it is not the XVA view's peak"),
        F('limits', 'Table', parts=CreditLimit,
          description='Each credit limit the set draws on, its usage read with the trade, absent '
                      'where no limit covers the counterparty')]


class XvaProfile(Answer):
    """`GET /book/xva/{reference}/profile`: one netting set's exposure profile, off its row."""
    fields = [
        F('reference', 'Text', description='The netting set the profile is of'),
        F('result_id', 'Text', description='The run the profile comes from'),
        F('as_of', 'Text',
          description="When that run's row was filed, on the service's clock"),
        F('moved', 'Text',
          description="What the set's row says of the run beside the book as it stands "
                      "(`XvaRow`'s `moved`), blank where the run priced the job a recalc would "
                      'run now'),
        F('profile', 'Container', description='The exposure on each date the run priced, in the '
                                              "report currency its XVA row names", parts=[
            F('columns', 'Table',
              description='The exposure columns: EE the expected positive exposure, ENE the '
                          'expected negative exposure, and PFE with a percentile, such as PFE 95, '
                          "the potential future exposure at that percentile of the set's value"),
            F('index', 'Table',
              description="The profile's dates, the first being the day the run priced"),
            F('data', 'Table',
              description='One row per date, one exposure per column')])]


#: What a read of the desk's quotes says beside them (`quote_read`).
QUOTE_READ = [
    F('as_of', 'Text',
      description="When this read was answered, on the service's clock, which where each quote "
                  'stands is measured to'),
    F('firm_seconds', 'Integer',
      description="How long a quote stays firm under the book's quote policy now, in seconds, "
                  'blank where it declares no window'),
    F('policy_refused', 'Text',
      description="Why the book's quote policy will not read, blank where it reads")]


#: Where a quote stands at the read that carried it (`quote_stands`).
STANDS = [
    F('stands', 'Text',
      values=['firm', 'quoted', 'accepted', 'refused', 'lapsed', 'booked'],
      description='Where the quote stands, the open first: firm, inside its window; quoted, no '
                  'window is declared; accepted, the client took it and no tier admitted the '
                  "fill; refused, the book's quote policy will not read; lapsed, past its "
                  'window; booked, its trade is in the book'),
    F('firm_until', 'Text',
      description='When the firm window closes, blank where the quote is held, no window is '
                  'declared or the time it was given does not read as a time')]


#: An acceptance as filed: where the quote landed on the record and the ticket it books.
ACCEPTED = F('accepted', 'Container', default=None,
             description='The acceptance on the record, once one is filed', parts=[
                 F('lsn', 'Integer',
                   description="The record's position of the accepted quote"),
                 F('ticket', 'Text',
                   description='The ticket the booking carries, which an approval signs')])


#: When a quote was given, and by whom.
QUOTED = [F('quoted_at', 'Text',
            description="When the quote was given, on the service's clock"),
          F('quoted_by', 'Text',
            description='The seat that asked for the quote, blank where none was named')]


#: A hash a quote pinned when it was given beside the one standing at its acceptance.
PINNED = [F('pinned', 'Text', description='The hash the quote pinned when it was given'),
          F('current', 'Text', description='The hash standing when the quote was accepted'),
          F('moved', 'Bool', description='Whether the two differ')]


class Booked(Answer):
    """Where a trade was booked: its fill on the record and the node of the book file holding it."""
    fields = [
        F('lsn', 'Integer',
          description="The record's position of the fill, blank on a desk keeping no record"),
        F('deal_path', 'Text', description='Where the book file holds the trade')]


class Booking(Answer):
    """`POST /book/deals` and `POST /book/quote`: a deal booked, filled, restruck or deleted, or a
    quote accepted - or why not."""
    fields = [
        F('written', 'Bool', description='Whether the book file was written'),
        F('etag', 'Text',
          description='The hash of the book file as the booking leaves it, which a client holding '
                      'another reads the book again on'),
        F('deal_path', 'Text', default=None,
          description='Where the book file holds the trade booked, filled or restruck'),
        F('deleted', 'Text', default=None,
          description='The reference of the deal a delete took out of the book file'),
        F('refused', 'Table', default=None,
          description='Why nothing was booked, a sentence each'),
        F('validate', 'Container', default=None,
          description='What the book with the booking in it says against itself, the whole book '
                      'judged as a validation judges it', parts=[
              F('deals', 'Container',
                description="The messages against each deal of the book, by the deal's reference"),
              F('factors', 'Table',
                description='The price factors the book names that its market holds nothing for'),
              F('calculation', 'Table',
                description="What the declarations of the book's calculation say against it")]),
        F('recorded', 'Container', default=None,
          description='The fill or restrike the record filed for the booking', parts=[
              F('lsn', 'Integer', description="The fact's position in the record"),
              F('actor', 'Text', description='The seat the fact is filed under'),
              F('book', 'Text', description='The book the fact names'),
              F('effective_time', 'Text',
                description='When the fact is true, as the booking stated it, blank where it '
                            'states none and is true when recorded'),
              F('record_time', 'Text',
                description="When the record took the fact, on its writer's clock in UTC"),
              F('event_type', 'Text', values=['fill', 'amendment'],
                description='The kind of fact: fill for a booking or a fill, amendment for a '
                            'restrike'),
              F('event_version', 'Integer',
                description="The version of the record's grammar the fact is written in"),
              F('entitlement_class', 'Text',
                description='The class of seats entitled to read the fact'),
              F('idempotency_tag', 'Text',
                description='The hash of what makes the fact itself, so the same booking sent '
                            'again lands where it stands'),
              F('prev_hash', 'Text',
                description='The hash of the fact before it, which chains the record'),
              F('event_hash', 'Text',
                description='The hash of the fact chained to the one before it'),
              F('coalesced', 'Bool',
                description='Whether the record already held the fact and the booking landed on '
                            'it again'),
              F('instrument', 'Text',
                description='The address of the terms the fill books or the restrike moves'),
              F('amended_to', 'Text', default=None,
                description='The address of the terms a restrike moved the position onto')]),
        F('ticket', 'Text', default=None,
          description="The hash of the book's plan with the trade in it and the trade's own "
                      'fields, which an approval signs'),
        F('tier', 'Container', default=None,
          description="The approval tier the ticket fell in, where the desk's tiers policy routed "
                      'it', parts=[
              F('name', 'Text', description='The tier, as the tiers policy names it'),
              F('four_eyes', 'Bool',
                description="Whether the tier wants a second seat's approval"),
              F('approval_lsn', 'Integer',
                description="The record's position of the approval that stands over the ticket, "
                            'blank where it waits on one'),
              F('fell_past', 'Table',
                description='One sentence per check an earlier tier failed the ticket on, empty '
                            'where it fell in the first'),
              F('size', 'Container',
                description="The ticket's size in the currency of the last cap on its route: its "
                            "largest amount crossed at the book's spots and times its quantity "
                            "(an FX trade's either side, a strip's times its fixings still to "
                            "come, a quote's never below the notional it was struck on), blank "
                            'where no tier caps a notional')]),
        F('waits_on', 'Text', default=None,
          description='Who the ticket waits on, in the words of its tier, where it waits'),
        ACCEPTED,
        F('firmness', 'Container', default=None,
          description="The record's verdict that the quote could still be booked as it was "
                      'given', parts=[
              F('plan', 'Container', parts=PINNED,
                description='The book plan the quote was priced against, and the plan standing'),
              F('pillar', 'Container',
                description='How old the board the quote was struck on was, and the window the '
                            'desk holds it to', parts=[
                    F('age', 'Float',
                      description="The age of the board's oldest stamped quote when the quote was "
                                  'struck, in seconds, blank where none was stamped'),
                    F('window', 'Float',
                      description='The oldest a board may be, in seconds, blank where the desk '
                                  'declares none'),
                    F('firm', 'Bool', description='Whether the board was inside that window')]),
              F('market', 'Container', parts=PINNED,
                description='The market values the quote was struck on, and the values standing'),
              F('firm', 'Bool', description='Whether the quote could be booked'),
              F('refusals', 'Table',
                description='Why it could not, a sentence each, empty where it could')]),
        F('valuation_configuration', 'Container', default=None,
          description='The spot models the quote priced on, which its acceptance added to the '
                      'book'),
        F('booked', 'Container', default=None, parts=Booked,
          description='Where the trade sent again already stands on the record and in the book '
                      'file'),
        F('note', 'Text', default=None,
          description='What a booking sent again found, and that nothing more was filed')]


class PendingQuote(Answer):
    """`GET /book/quote/{quote_id}`: the pending trade filed under a quote, and where it stands."""
    fields = [
        F('quote', 'Container', parts=structures.Quote,
          description='The quote as it was given'),
        F('deal', 'Container',
          description="The structure as the client's paper, which an acceptance books the mirror "
                      'of'),
        F('terms', 'Text',
          description='The hash of what an acceptance books - the trade, its netting set and the '
                      'spot models it adds to the book'),
        F('request', 'Text', default=None,
          description="The client's request as relayed, on a desk keeping a record"),
        F('portfolio', 'Text', default=None,
          description="The node of the book's tree the trade books into, on a desk keeping a "
                      'record'),
        F('pinned', 'Container', default=None,
          description='The book plan and market values the quote was struck on, on a desk keeping '
                      'a record'),
        ACCEPTED,
        F('booked', 'Container', default=None, parts=Booked,
          description='Where the trade was booked, once it is')] + QUOTED + QUOTE_READ + STANDS


class QuoteGiven(Answer):
    """One quote the desk has given, as the list of quotes reads it."""
    fields = [
        F('quote_id', 'Text',
          description='The identifier the quote is filed under'),
        F('unreadable', 'Text', default=None,
          description="Why the quote's file will not read, beside which nothing else is told"),
        F('structure', 'Text', default=None, description='The structure quoted'),
        F('variation', 'Text', default=None,
          description='Which way the structure is dealt, blank where it is dealt one way'),
        F('netting_set', 'Text', default=None,
          description="The client's netting set the trade books into"),
        F('net', 'Float', default=None,
          description="The quote's net in its currency, as the quote itself states it"),
        F('currency', 'Text', default=None, description="The quote's currency"),
        F('charged_on', 'Text', default=None,
          description="The term that carries the desk's charge, or premium where nothing was "
                      'solved and the net is what the client pays'),
        F('premium', 'Container', default=None,
          description='What the client pays for the structure, as the quote states it',
          parts=[F('amount', 'Float',
                        description='The money the client pays, negative where it is paid'),
                      F('currency', 'Text',
                        description='The currency the premium is paid in')]),
        F('portfolio', 'Text', default=None,
          description="The node of the book's tree the trade books into, blank on a desk keeping "
                      'no record'),
        F('reference', 'Text', default=None,
          description="The reference the quote's trade books under, which finds it in the book "
                      'file wherever a deletion ahead of it moves it'),
        ACCEPTED,
        F('booked', 'Container', default=None, parts=Booked,
          description='Where the trade was booked, blank where it is not')] + [
        F(f.name, f.type, default=None, values=f.values, description=f.description)
        for f in QUOTED + STANDS]


class QuotesView(Answer):
    """`GET /book/quotes`: every quote the desk has given, newest first."""
    fields = QUOTE_READ + [F('quotes', 'Table', parts=QuoteGiven,
                             description='Every quote given, newest first')]
