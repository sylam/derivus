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

"""What a sales desk sells, declared - and the runner that turns one into a priced quote.

A STRUCTURE is a subclass of `Structure`. Its name is the registry key, and it states four things
and no logic at all:

  - `vernacular`, the names a salesperson says out loud
  - `fields`, `schema.F` descriptors for the PARAMETERS a client quotes in
  - `legs`, each naming a declared `Instrument` type plus the PARTIAL deal block the structure
    pins, and the parameter SLOTS mapped onto the rest. The Instrument store's declarations already
    ARE the leg's field schema, so a leg restates no deal fields
  - `recipe`, an ordered list of `Price` and `Solve` steps, or a `SolveUnknown` moving the one
    ticket parameter the structure finds blank

A structure dealt MORE THAN ONE WAY declares `variations` in place of `legs` - an exporter flooring
the pair and an importer capping it are one product and two bookings - each with the side of the
pair its client buys, the parameters only it takes and its own legs. `variation_for` is one rule
for every structure: it selects the one variation everything the ticket states is consistent with.

`quote()` is the runner, and it owns every conversion, once.

MARKET AXIS vs ENGINE AXIS. A desk quotes USDZAR 15.50 - ZAR per USD - while `FXOptionDeal` prices
an option on `Underlying_Currency` settled in `Currency`. When the notional is the pair's QUOTE
currency the deal's axis is the reciprocal of the quoted one, so `Strike_Price = 1/K` and the
option sense inverts with it: a market Call is an engine Put. A barrier's `Barrier_Price` inverts
as a strike does and its DIRECTION flips with it, while In/Out never moves. When the notional is
the BASE currency the two axes agree and nothing is converted. No structure knows any of this.

An ACCRUAL leg asks the axis question once more, and one answer is that a TARGET does not cross:
it is a sum of DIFFERENCES, and `1/S - 1/K` is not the reciprocal of `S - K`, so a TARF is quoted
on the pair's BASE currency and refuses the other side by name. A LEVEL crosses exactly as a
barrier does, and a leverage is a ratio that never converts. See `furnish_accrual`.

PARAMETERS vs A DEAL. The runner fills the shared block from the parameters, then the leg's pinned
block, then its slots. `expiry` is a tenor the job grammar parses, dated as the FX market dates it
on the pair's own calendars (`tenor_dates`), or an ISO date for a broken one; anything else refuses
by name rather than landing on today. Every step prices ONE leg against a deep copy of the whole
book document with the deal tree emptied. `Price` is a plain base valuation; `Solve` is
`derivus.solve_deal_field`, bracketed.

A SPREAD IS QUOTED; A MID IS BOOKED. The book's `FXVol` surface is bootstrapped from
`Quoted_Market_Value` alone, while the `FXVolPrices` block beside it may carry each pillar's
`Quoted_Bid`/`Quoted_Ask` as data, and this module is that data's only reader. Every leg prices at
the MID and the two-way is a CHARGE on the coordinate the recipe solves, the shape the sales margin
already has: each leg's vega is read per QUOTED PILLAR at the mid solution and charged that
pillar's own half-spread, `sum |vega| x half`, so the side a pillar is dealt on follows the RISK
rather than the leg's label. `net_mid` is the finished legs at mid and `net` is that plus the
charge. A book carrying no two-way quotes exactly as it always has, to the bit.

THE RISK PRICES THE SPREAD. A trade's charge is the cost of hedging the RESIDUAL it leaves on the
book, at the market's own two-way. The composed candidate is MIRRORED - the verb the booking uses -
and the book's vol risk is read with it and without it in QUOTE space, off `Quote_Sensitivity`.
Each bucket's move in ABSOLUTE risk is charged that bucket's own half-spread, and `participation`
of any saving comes off the spread. The `Quote Policy` block declares the mandate and its ABSENCE
is the feature's off switch.

THE SPOT IS LIVE, THE SURFACE IS TICKED. `with_live_spots` is the inverse of `engine_spot` and the
one seam a caller writes a terminal's number through: a spot is `bind='value'` data that moves
between prints, while a delta-quoted surface is read at whatever spot is standing. Every quote says
which it used under `spot`, read off the document it priced.
"""

import collections
import copy
import functools
import json
import math
import time

from . import utils
from . import schema
from .schema import F, Answer


class Leg(object):
    """One named leg of a structure: a declared `Instrument` type, what the structure PINS on it,
    and which parameter fills each remaining slot.

    `pinned` is a partial deal block - only the fields the structure itself decides. `Option_Type`
    is pinned on the PAIR (a Call is the right to buy the base currency at the strike) and the
    runner puts it on the engine's axis along with the strike. `slots` maps a DEAL field to a
    PARAMETER name, so `{'Strike_Price': 'floor'}` strikes this leg at what the client called the
    floor. A field named by neither takes the shared block's or the Instrument declaration's value.
    """
    __slots__ = ('role', 'deal_type', 'pinned', 'slots')

    def __init__(self, role, deal_type, pinned=None, slots=None):
        self.role = role
        self.deal_type = deal_type
        self.pinned = dict(pinned or {})
        self.slots = dict(slots or {})

    @classmethod
    def vanilla(cls, role, slots=None, **pinned):
        """A European `FXOptionDeal` leg pinning `pinned` - every vanilla a structure sells."""
        return cls(role, 'FXOptionDeal', dict(Option_Style='European', **pinned), slots)

    def descriptor(self):
        """This leg as a `mapping['Structure'][...]['legs']` entry."""
        return {'deal_type': self.deal_type, 'pinned': dict(self.pinned), 'slots': dict(self.slots)}


class Variation(object):
    """One way a structure is dealt: whose side of the pair it serves, the parameters only it
    takes, and its legs.

    A forward extra is one structure and two BOOKINGS - an exporter flooring the pair and an
    importer capping it - so a structure dealt more than one way declares `variations` in place of
    `legs` and keeps `fields` for what every form shares. `buys` is 'base' or 'quote', the side the
    CLIENT buys, which is what a stated direction selects on; a variation's own `fields` are
    required exactly as the shared ones are.
    """
    __slots__ = ('buys', 'fields', 'legs')

    #: The side of the pair a variation's client buys.
    BUYS = F('buys', 'Text', values=['base', 'quote'], description='The side the client buys')

    def __init__(self, buys, fields, legs):
        self.buys, self.fields, self.legs = buys, list(fields), list(legs)

    def descriptor(self):
        """This variation as a `mapping['Structure'][...]['variations']` entry."""
        return {'buys': self.buys,
                'fields': {f.name: f.descriptor() for f in self.fields},
                'legs': {leg.role: leg.descriptor() for leg in self.legs}}


class Premium(object):
    """The premium of legs already priced, as a solve TARGET.

    `Premium('protection')` is that leg's own value; the arithmetic (`-Premium('a')`,
    `Premium('a') + Premium('b')`) makes a financing leg's target the negative of everything bought
    so far, which is what "zero cost" means once a sold leg's value carries its own sign.
    """
    __slots__ = ('terms',)

    def __init__(self, *roles, **kwargs):
        terms = kwargs.pop('terms', None)
        if kwargs:
            raise TypeError('Premium takes roles and terms, not {}'.format(sorted(kwargs)))
        self.terms = dict(terms) if terms else {role: 1.0 for role in roles}

    def __neg__(self):
        return Premium(terms={role: -weight for role, weight in self.terms.items()})

    def __add__(self, other):
        terms = dict(self.terms)
        for role, weight in other.terms.items():
            terms[role] = terms.get(role, 0.0) + weight
        return Premium(terms=terms)

    def value(self, premiums):
        """This combination against `{role: premium}`. A role not yet priced refuses by name: a
        recipe targeting a leg it has not reached is mis-ordered, not empty."""
        missing = sorted(set(self.terms) - set(premiums))
        if missing:
            raise ValueError('{} is targeted before it is priced'.format(', '.join(missing)))
        return sum(weight * premiums[role] for role, weight in self.terms.items())

    def __str__(self):
        parts = ['{}Premium({}){}'.format(
            '-' if weight < 0 else '+', role,
            '' if abs(weight) == 1.0 else ' * {:g}'.format(abs(weight)))
            for role, weight in self.terms.items()]
        return ' '.join(parts).lstrip('+')


class Price(object):
    """Value one leg as it stands - a base valuation of that leg alone against the book."""
    __slots__ = ('role',)

    def __init__(self, role):
        self.role = role

    def describe(self):
        return 'Price {}'.format(self.role)


class Solve(object):
    """Move one field of one leg until that leg's own value lands on `target`.

    `target` is a float literal or a `Premium` combination over legs the recipe has already priced.
    The field is the DEAL's, so a strike solve moves `Strike_Price` on the engine axis and the
    runner reports the market reading beside it.
    """
    __slots__ = ('role', 'field', 'target')

    #: A strike solve's ends as multiples of the spot: a vanilla is monotone in its strike.
    STRIKE_BRACKET = (0.25, 4.0)
    #: An accrual strike's, moved in: a strip saturates low and prices NaN off quoted moneyness.
    ACCRUAL_BRACKET = (0.5, 2.0)
    #: How far a seeded re-solve looks either side of its root, as a fraction of it.
    SEED_BRACKET = 0.02

    def __init__(self, role, field, target):
        self.role = role
        self.field = field
        self.target = target

    def describe(self):
        return 'Solve {}.{} to {}'.format(
            self.role, self.field,
            str(self.target) if isinstance(self.target, Premium) else '{:g}'.format(self.target))


class SolveUnknown(object):
    """Move the one TICKET parameter the structure finds blank until every leg together is worth
    the parameter `target` names, less the desk's charge.

    A `Solve` moves one field of one leg, while a ticket parameter may enter several legs - a
    wedding cake's coupon is the increment of its own tier and of the one inside it - or none by
    name, as a tier width does. So the structure says which parameter is blank and its bracket
    (`unknown`) and writes a candidate into the ticket (`completed`), and the runner rebuilds and
    prices every leg at each candidate. A ticket leaving nothing blank prices its legs as stated.
    """
    __slots__ = ('target',)

    def __init__(self, target):
        self.target = target

    def describe(self):
        return 'Solve the one blank parameter to {}'.format(self.target)


class Loads(collections.namedtuple('Loads', 'document context')):
    """The book as a quote loads it: its wire `document`, and `context`, which makes the new Context
    each load of it is made on - in a quote, one holding the calendar parse of its first load
    (`Context.reading`), while each reads the market off the file it names."""

    @classmethod
    def of(cls, book):
        """`book` itself where it is one, else that document's own loads, each on a bare Context."""
        from . import Context
        return book if isinstance(book, cls) else cls(book, Context)

    def market(self):
        """`market_of` the book, loaded on a context of its own."""
        return market_of(self.document, context=self.context())


def crossed(deal_type, block):
    """`block` read from the other side of the pair: its option sense and barrier direction flipped
    under `deal_type`'s own declarations, every other field as written. In/Out never moves."""
    declared = schema.declared_fields(schema.deal_class(deal_type))
    return {key: schema.flipped(declared[key], value) if key in ('Option_Type', 'Barrier_Type')
            else value for key, value in block.items()}


def reflected(variation, rename, fields):
    """`variation`'s mirror image: the same structure dealt for the other side of the pair.

    Every leg is `crossed`, a level said about the pair reading the other way round for a client
    standing the other side of it. `Buy_Sell` does NOT move: it is the CLIENT's side on both
    sheets - an importer buys their protection exactly as an exporter buys theirs - so paper
    becoming the bank's position stays `mirror`'s one seam.

    `rename` is the variation's own parameters under their mirror names (`{'floor': 'cap'}`),
    applied to the leg slots that fill from them, and `fields` is those mirror parameters as the
    declarer writes them: prose says what a level MEANS to the client on that side, which is not
    something a rename can derive.
    """
    return Variation(schema.flipped(Variation.BUYS, variation.buys), fields, [
        Leg(leg.role, leg.deal_type, crossed(leg.deal_type, leg.pinned),
            {field: rename.get(slot, slot) for field, slot in leg.slots.items()})
        for leg in variation.legs])


class Structure(object):
    """What every structure shares. A structure is a subclass declaring `vernacular`, `fields`,
    `legs` or `variations`, and `recipe` - and nothing else."""

    #: The parameters every structure quotes in, listed first in its `fields`.
    QUOTED = (F('pair', 'Text',
                description='The market pair, base then quote - USDZAR is ZAR per USD'),
              F('expiry', 'Text',
                description="Tenor dealt on the book's Base_Date - 1W, 3M, 1Y - or an ISO date for "
                            "a broken expiry"),
              F('notional', 'Float',
                description='The amount, in notional_currency, each leg is struck on'),
              F('notional_currency', 'Text',
                description='Which side of the pair the notional is in; it becomes the option '
                            'underlying, and naming the quote currency is what inverts the strike '
                            'axis'))
    #: Which way a structure with variations is dealt, as the client's own two cashflows: they
    #: choose a form rather than fill a leg, so a blank states no direction and is never completed.
    SELL_CURRENCY = F('sell_currency', 'Text', default='',
                      description='Currency the client sells: one side of pair')
    BUY_CURRENCY = F('buy_currency', 'Text', default='',
                     description='Currency the client buys: the other side of pair')
    SELECTORS = (SELL_CURRENCY, BUY_CURRENCY)
    #: The desk's quoting mandate, a section of the job beside `Calculation`; no block, no policy.
    POLICY = schema.Group('Quote Policy', 'Quote policy', [
        F('participation', 'Float', default=0.5,
          description='The share of a measured hedge-cost saving passed to the client'),
        F('floor', 'Text', default='mid',
          description="Where a tightened quote stops: 'mid', which it never crosses"),
        F('scope', 'Text', default='vol',
          description="The book the residual is measured in: 'vol'"),
        F('bucket_limit', 'Float', default=None,
          description='The |risk after| per bucket, in its own vega units, past which nothing '
                      'is tightened; none is no limit'),
        F('min_ticket_bp', 'Float', default=0.0,
          description='The floor under the edge, in bp of notional'),
        F('firm_seconds', 'Float', default=600,
          description='How long a quote stays approvable, in seconds')])
    #: The factor family a leg's `FX_Volatility` names; its quotes are filed as this plus `Prices`.
    SURFACE = 'FXVol'
    #: The model an accrual leg is priced under where the book carries a calibration for its pair.
    spot_model = 'LogVar2FJ'
    #: What it calls a strike of each option sense on the pair, lowest first: its strikes keep
    #: that order, and a strike its recipe solves across a stated one refuses (`ordered_strikes`).
    order = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if 'vernacular' not in vars(cls):
            raise TypeError('{} declares no vernacular - a structure states the names a desk says, '
                            'its fields, its legs or variations, and its recipe'.format(
                                cls.__name__))

    @staticmethod
    def strike(name, description):
        """A strike-like parameter: a market-terms number the runner converts to the engine axis."""
        return F(name, 'Float', description=description + (
            '. In MARKET terms, as the pair is quoted (USDZAR 15.50)'))

    @classmethod
    def dealt(cls, legs, params):
        """The declared `legs` this ticket deals: every one."""
        return legs


class Straddle(Structure):
    """Both wings at one strike, both bought - the way volatility itself is traded."""
    vernacular = 'straddle, at-the-money volatility, vol trade'
    fields = [*Structure.QUOTED,
              Structure.strike('strike', 'The one strike both wings are struck at')]
    legs = [Leg.vanilla('call', {'Strike_Price': 'strike'}, Option_Type='Call', Buy_Sell='Buy'),
            Leg.vanilla('put', {'Strike_Price': 'strike'}, Option_Type='Put', Buy_Sell='Buy')]
    recipe = [Price('call'), Price('put')]


class Strangle(Structure):
    """The straddle's wings pulled apart: both bought, each at its own strike, so the client pays
    less and needs a bigger move. Both strikes are the client's - nothing is solved."""
    vernacular = 'strangle, wide straddle, bought cylinder'
    fields = [*Structure.QUOTED,
              Structure.strike('floor', 'The lower strike, bought as a put on the pair'),
              Structure.strike('cap', 'The upper strike, bought as a call on the pair')]
    legs = [Leg.vanilla('floor', {'Strike_Price': 'floor'}, Option_Type='Put', Buy_Sell='Buy'),
            Leg.vanilla('cap', {'Strike_Price': 'cap'}, Option_Type='Call', Buy_Sell='Buy')]
    recipe = [Price('floor'), Price('cap')]


class ZeroCostCollar(Structure):
    """Protection paid for by giving up the other side. The client names the level they want; the
    other one is whatever strike makes the sold wing fund the bought one exactly, which is why it
    is solved rather than quoted.

    An exporter floors the pair and an importer caps it, so the level the ticket names IS which of
    the two is being dealt.
    """
    vernacular = 'zero-cost collar, range forward, cylinder'
    fields = [*Structure.QUOTED, *Structure.SELECTORS]
    variations = {'floor': Variation(
        'quote', [Structure.strike('floor', 'The protected level; the cap is solved to fund it')],
        [Leg.vanilla('protection', {'Strike_Price': 'floor'}, Option_Type='Put', Buy_Sell='Buy'),
         Leg.vanilla('financing', Option_Type='Call', Buy_Sell='Sell')])}
    variations['cap'] = reflected(
        variations['floor'], {'floor': 'cap'},
        [Structure.strike('cap', 'The protected level; the floor is solved to fund it')])
    recipe = [Price('protection'),
              Solve('financing', 'Strike_Price', -Premium('protection'))]
    order = {'Put': 'floor', 'Call': 'cap'}


class Seagull(Structure):
    """A collar cheapened by selling a second wing. The client names the level they want protected
    and the one past which they are willing to be unprotected again; the third strike is solved so
    the three legs sum to nothing."""
    vernacular = 'seagull, three-way, participating collar'
    fields = [*Structure.QUOTED, *Structure.SELECTORS]
    variations = {'floor': Variation(
        'quote', [Structure.strike('floor', 'The protected level; the cap is solved against it'),
                  Structure.strike('lower_floor',
                                   'Where protection stops, sold back against the floor')],
        [Leg.vanilla('protection', {'Strike_Price': 'floor'}, Option_Type='Put', Buy_Sell='Buy'),
         Leg.vanilla('participation', {'Strike_Price': 'lower_floor'},
                     Option_Type='Put', Buy_Sell='Sell'),
         Leg.vanilla('financing', Option_Type='Call', Buy_Sell='Sell')])}
    variations['cap'] = reflected(
        variations['floor'], {'floor': 'cap', 'lower_floor': 'upper_cap'},
        [Structure.strike('cap', 'The protected level; the floor is solved against it'),
         Structure.strike('upper_cap', 'Where protection stops, sold back against the cap')])
    recipe = [Price('protection'), Price('participation'),
              Solve('financing', 'Strike_Price', -Premium('protection', 'participation'))]
    order = {'Put': 'floor', 'Call': 'cap'}


class ForwardExtra(Structure):
    """A zero-cost forward extra, in the client's stated cashflow direction.

    A client selling the pair's quote currency and buying its base currency caps the pair: they buy
    a call and fund it by selling a down-and-in put. A client selling the base and buying the quote
    floors the pair: they buy a put and fund it by selling an up-and-in call. Once the sold wing
    knocks in, either form reverts to a forward at the named cap or floor.
    """
    vernacular = 'forward extra, forward plus, at-worst forward'
    fields = [*Structure.QUOTED, *Structure.SELECTORS]
    variations = {'floor': Variation(
        'quote', [Structure.strike('floor', 'The floor: the rate the client is protected at, and '
                                            'the forward the structure reverts to once the '
                                            'barrier trades')],
        [Leg.vanilla('protection', {'Strike_Price': 'floor'}, Option_Type='Put', Buy_Sell='Buy'),
         Leg('reversion', 'FXBarrierOption',
             {'Option_Type': 'Call', 'Buy_Sell': 'Sell', 'Barrier_Type': 'Up_And_In'},
             {'Strike_Price': 'floor'})])}
    variations['cap'] = reflected(
        variations['floor'], {'floor': 'cap'},
        [Structure.strike('cap', 'The cap: the rate the client is protected at, and the forward '
                                 'the structure reverts to once the barrier trades')])
    recipe = [Price('protection'),
              Solve('reversion', 'Barrier_Price', -Premium('protection'))]


class TargetRedemptionForward(Structure):
    """A better rate than the forward at every fixing, bought with gearing and a redemption cap.

    At each fixing to the tenor the client deals `notional` at the solved strike: they accrue a
    favourable move and take `leverage` times the notional on an unfavourable one, and the strip
    ends at the fixing whose accrual reaches `target`, which pays only what is left of the target.
    The STRIKE is therefore the solved coordinate and the premium is zero.

    ONE leg, because the deal itself is the strip: `FXTARFOptionDeal` prices every fixing, the
    knock-out and the partial accrual that fills the target, so the recipe has no `Price` step.

    `notional` is PER FIXING here - a 1M notional on a 1M-fixing 1Y TARF deals a million twelve
    times - and always in the pair's BASE currency, since a target has no reading on the reciprocal
    axis. `furnish_accrual` refuses the other side by name.

    It is dealt BOTH WAYS, and neither is a level a ticket could name it by: the client buying the
    base at every fixing accrues as the pair rises and the one selling it accrues as the pair
    falls, so the direction is the only thing that tells the two apart and a TARF states one.
    """
    vernacular = 'tarf, target redemption forward, target forward'
    fields = [*Structure.QUOTED, *Structure.SELECTORS,
              F('fixing_frequency', 'Text',
                description='How often the strip fixes - 1M, 3M - the k-th fixing the expiry of a '
                            'vanilla k periods long'),
              F('target', 'Float',
                description='The accrual cap that redeems the strip, in the PAIR\'s own units - '
                            '1.5 on USDZAR is 1.50 rand of cumulative favourable move - filled by '
                            'fixings above the strike for a client buying the base and below it '
                            'for one selling, the fixing that fills it paying only what is left'),
              F('leverage', 'Float', default=2.0,
                description='The loss-side gearing: how many notionals the client deals on an '
                            'unfavourable fixing, against one on a favourable one')]
    variations = {'buy': Variation('base', [], [
        Leg('tarf', 'FXTARFOptionDeal',
            {'Option_Type': 'Call', 'Buy_Sell': 'Buy',
             'Settlement_Style': 'Cash', 'Option_Style': 'European'},
            {'TargetLevel': 'target'})])}
    variations['sell'] = reflected(variations['buy'], {}, [])
    recipe = [Solve('tarf', 'Strike_Price', 0.0)]


class Accumulator(Structure):
    """The same bargain with a LEVEL instead of a cap: accumulate at a better-than-forward strike
    until the pair trades through the knock-out.

    The client deals `notional` at each fixing at the solved strike, geared `leverage` times against
    them on an unfavourable one, and the whole strip cancels at the first fixing that observes the
    pair at or beyond `knockout`. That knock-out is a LEVEL on the spot, so it crosses to the engine
    axis exactly as a barrier does and an accumulator quotes from either side of the pair.

    The knock-out is observed ON THE FIXING DATES rather than continuously -
    `FXAccumulatorOptionDeal`'s own declaration.

    The DECUMULATOR is the same strip sold: the client deals the base away at each fixing, accrues
    as the pair falls and knocks out below. Both forms name their level `knockout`, so like the
    TARF it is the DIRECTION that says which is being dealt.
    """
    vernacular = 'accumulator, decumulator, accumulator forward, accu'
    fields = [*Structure.QUOTED, *Structure.SELECTORS,
              F('fixing_frequency', 'Text',
                description='How often the strip fixes - 1M, 3M - the k-th fixing the expiry of a '
                            'vanilla k periods long'),
              Structure.strike('knockout',
                               'The level that cancels the strip at the first fixing observing '
                               'the pair at or beyond it: above spot for a client buying the base, '
                               'an accumulator, and below spot for one selling it, a decumulator'),
              F('leverage', 'Float', default=2.0,
                description='The loss-side gearing: how many notionals the client deals on an '
                            'unfavourable fixing, against one on a favourable one')]
    variations = {'buy': Variation('base', [], [
        Leg('accumulator', 'FXAccumulatorOptionDeal',
            {'Option_Type': 'Call', 'Buy_Sell': 'Buy', 'Barrier_Type': 'Up_And_Out'},
            {'Barrier_Price': 'knockout'})])}
    variations['sell'] = reflected(variations['buy'], {}, [])
    recipe = [Solve('accumulator', 'Strike_Price', 0.0)]


class RangeAccrual(Structure):
    """A coupon for every fixing inside a range: one to four nested tiers, the innermost paying the
    most - a range accrual with one, a wedding cake with more.

    Each tier is `[floor, cap]` in MARKET terms and a `coupon` in percent a year on the notional,
    earned in full where every fixing lands inside it and apportioned equally over the fixings. It
    books as one `FXRangeAccrualDeal` per tier paying the INCREMENT over the tier outside it, so a
    fixing in the innermost range earns every increment, its own coupon. The notional is what the
    coupon accrues on and is paid in, so `notional_currency` is the legs' settlement currency.

    The desk states every cell but one and the `premium` the client pays, and the blank is solved
    to it; with coupons alone the unknown is the one width `w` putting the k-th innermost tier at
    `F e^-kw` to `F e^kw` about the forward `F` to the delivery; with every cell stated and no
    premium the premium is quoted. `unknown` says which, `completed` writes a candidate into the
    ticket.
    """
    vernacular = 'range accrual, wedding cake, corridor, fairway, digital range'
    TIERS = F('tiers', 'Table', parts=[
        F('floor', 'Float', description='The tier\'s lower level in MARKET terms (USDZAR 17.50); '
                                        'blank is the unknown'),
        F('cap', 'Float', description='The tier\'s upper level in MARKET terms; blank is the '
                                      'unknown'),
        F('coupon', 'Float', description='The coupon a year the tier earns, a percentage of the '
                                         'notional - 5 meaning five percent a year - earned in '
                                         'full where every fixing lands inside the tier and '
                                         'apportioned equally over the fixings, blank where it '
                                         'is the unknown')],
        description='One row per tier, nested; the innermost pays the most')
    #: A tier's cells, in the order a row states them.
    CELLS = tuple(f.name for f in TIERS.parts)
    fields = [*Structure.QUOTED,
              F('fixing_frequency', 'Text',
                description='How often the strip fixes - 1M, 3M - the k-th fixing the expiry of a '
                            'vanilla k periods long'),
              F('premium', 'Float', default=0.0,
                description='What the client pays for the structure, in notional_currency, '
                            'positive where the client pays: stated, the target the one blank '
                            'tier cell is solved to, and blank or nought - which reads as blank - '
                            'to have the premium quoted'),
              TIERS]
    legs = [Leg('tier_{}'.format(k), 'FXRangeAccrualDeal', {'Buy_Sell': 'Buy'})
            for k in (1, 2, 3, 4)]
    recipe = [SolveUnknown('premium')]
    #: The width solve's ends: the log step from one tier's bounds to the next.
    WIDTH_BRACKET = (1e-4, math.log(4.0))
    #: A coupon's ends, in percent a year, where no neighbouring tier's coupon bounds it.
    COUPON_BRACKET = (0.0, 100.0)
    #: How far inside its ends a cell's solve stays, as a fraction of the span: each end is a tier
    #: meeting its neighbour or admitting nothing, which the engine refuses.
    OPEN = 1e-9

    @classmethod
    def dealt(cls, legs, params):
        """One leg per tier the ticket states, innermost first."""
        return legs[:len(params['tiers'])]

    @classmethod
    def ordered(cls, params):
        """The ticket's tiers innermost first as `(row, [floor, cap, coupon])`, a blank cell None.

        Refused by name where they are not a cake: more tiers than legs, a negative cell, a range
        admitting nothing, and - sorted by width where every bound is stated, else by coupon where
        every coupon is, else left as listed with nothing to compare - a band not strictly inside
        the next wider, overlapping bands having no single payoff per fixing, or a coupon not above
        the next wider one's, equal coupons being one tier.
        """
        rows = [(row, [cells.get(key) or None for key in cls.CELLS])
                for row, cells in enumerate(schema.read_row(cls.TIERS.parts, row) for row in params['tiers'])]
        if len(rows) > len(cls.legs):
            raise ValueError('RangeAccrual: {} tiers - a cake is one to {}'.format(
                len(rows), len(cls.legs)))
        for row, (floor, cap, coupon) in rows:
            for key, cell in zip(cls.CELLS, (floor, cap, coupon)):
                if cell is not None and cell < 0.0:
                    raise ValueError('RangeAccrual: tiers[{}].{} is {:g} - a level and a coupon '
                                     'are positive'.format(row, key, cell))
            if floor and cap and floor >= cap:
                raise ValueError('RangeAccrual: tiers[{}] floor {:g} is not below its cap {:g} - '
                                 'a range admitting nothing earns nothing'.format(row, floor, cap))
        if all(floor and cap for _, (floor, cap, _) in rows):
            rows.sort(key=lambda entry: entry[1][1] - entry[1][0])
        elif all(coupon for _, (_, _, coupon) in rows):
            rows.sort(key=lambda entry: -entry[1][2])
        else:
            return rows
        for (inner, (floor, cap, coupon)), (outer, (wide_floor, wide_cap, wide_coupon)) in zip(
                rows, rows[1:]):
            if floor and wide_floor and floor <= wide_floor or cap and wide_cap and cap >= wide_cap:
                raise ValueError('RangeAccrual: tiers[{}] is not strictly inside tiers[{}] - a '
                                 "cake's tiers nest, and bands that overlap have no single payoff "
                                 'per fixing'.format(inner, outer))
            if coupon and wide_coupon and coupon <= wide_coupon:
                raise ValueError('RangeAccrual: tiers[{}] pays {:g}%, no more than the {:g}% of '
                                 'tiers[{}] outside it - the innermost tier pays the most, and '
                                 'equal coupons are one tier: state them as one'.format(
                                     inner, coupon, wide_coupon, outer))
        return rows

    @classmethod
    def unknown(cls, params, spot):
        """`(path, bracket)` for the one parameter this ticket leaves to its premium, or
        `(None, None)` where every cell is stated and the premium is quoted. `spot` is the pair in
        market terms, bracketing an outermost level as a strike solve is bracketed.

        A cell's bracket is its neighbours' own: a coupon between the next wider tier's (else 0)
        and the next narrower's (else 100), a floor between the next wider tier's floor (else
        `Solve.STRIKE_BRACKET[0]` spot) and the next narrower's (else its own cap), a cap the
        mirror. The value is monotone in each, so a root is unique where it exists. Two blanks, a
        blank beside a blank premium, a tier stating no bound beside one that does and a ticket
        stating everything and a premium refuse by name.
        """
        rows = cls.ordered(params)
        blanks = ['tiers[{}].{}'.format(row, key) for row, cells in sorted(rows)
                  for key, cell in zip(cls.CELLS, cells) if cell is None]
        if not stated(params, 'premium'):
            if blanks:
                raise ValueError('RangeAccrual: {} {} blank and so is premium - a blank is solved '
                                 'to the premium the client pays, so state it, or state every '
                                 'tier and the quote is the premium'.format(
                                     ' and '.join(blanks), 'is' if len(blanks) == 1 else 'are'))
            return None, None
        bare = [row for row, (floor, cap, _) in rows if not (floor or cap)]
        if len(bare) == len(rows) and all(coupon for _, (_, _, coupon) in rows):
            return 'width', cls.WIDTH_BRACKET
        if bare and len(bare) < len(rows):
            raise ValueError('RangeAccrual: tiers[{}] states no floor or cap while another tier '
                             'does - the tiers are placed about the forward only where no tier '
                             'states a bound'.format(bare[0]))
        if len(blanks) != 1:
            raise ValueError('RangeAccrual: {} - a stated premium solves exactly one blank among '
                             'the tiers'.format(
                                 '{} are blank'.format(' and '.join(blanks)) if blanks else
                                 'every tier is stated and so is premium, leaving nothing to '
                                 'solve'))
        position = next(k for k, (_, cells) in enumerate(rows) if None in cells)
        floor, cap, coupon = rows[position][1]
        inner = rows[position - 1][1] if position else [None, None, None]
        outer = rows[position + 1][1] if position + 1 < len(rows) else [None, None, None]
        if coupon is None:
            low, high = outer[2] or cls.COUPON_BRACKET[0], inner[2] or cls.COUPON_BRACKET[1]
        elif floor is None:
            low, high = outer[0] or Solve.STRIKE_BRACKET[0] * spot, inner[0] or cap
        else:
            low, high = inner[1] or floor, outer[1] or Solve.STRIKE_BRACKET[1] * spot
        if low >= high:
            raise ValueError('RangeAccrual: no {} lies between {:g} and {:g}, the tiers either '
                             'side of it - a cake\'s tiers nest'.format(blanks[0], low, high))
        hair = cls.OPEN * (high - low)
        return blanks[0], (low + hair, high - hair)

    @classmethod
    def completed(cls, params, path, value, forward):
        """The ticket, its tiers as `[floor, cap, coupon]` whichever spelling they were stated in,
        with `value` written at `path` - one cell, or under `width` every tier's floor and cap, the
        k-th innermost at `F e^-kw` and `F e^kw` about `forward()`. `None` writes nothing."""
        tiers = [[row.get(key) for key in cls.CELLS]
                 for row in (schema.read_row(cls.TIERS.parts, row) for row in params['tiers'])]
        if path == 'width':
            centre = forward()
            for k, (row, _) in enumerate(cls.ordered(params), 1):
                tiers[row][:2] = [centre * math.exp(-k * value), centre * math.exp(k * value)]
        elif path is not None:
            row, key = path[len('tiers['):].split('].')
            tiers[int(row)][cls.CELLS.index(key)] = value
        return dict(params, tiers=tiers)

    @classmethod
    def tier(cls, params, position):
        """`(floor, cap, increment)` of the `position`-th innermost tier in market terms, the
        increment its coupon less the next wider tier's; None where a cell is blank."""
        rows = [cells for _, cells in cls.ordered(params)] + [[None, None, 0.0]]
        (floor, cap, coupon), wider = rows[position], rows[position + 1][2]
        return floor, cap, None if coupon is None or wider is None else coupon - wider


def registry():
    """`{name: class}` for every declared structure - each subclass of `Structure`."""
    return {cls.__name__: cls for cls in Structure.__subclasses__()}


def structure_named(name):
    """The structure class `name` refers to, or a refusal carrying the roster."""
    roster = registry()
    if name not in roster:
        raise ValueError('{!r} is not a structure - the roster is {}'.format(
            name, ', '.join(sorted(roster))))
    return roster[name]


def split_pair(pair):
    """A quoted pair as `(base, quote)`. 'USDZAR', 'USD/ZAR' and 'USD.ZAR' (the factor's own
    spelling) are the same pair; anything that is not two three-letter codes refuses, because
    guessing the split mis-books a trade."""
    text = str(pair).strip()
    codes = text.replace('.', '/').split('/') if '/' in text or '.' in text else [text[:3], text[3:]]
    if len(codes) != 2 or not all(len(c) == 3 and c.isalpha() for c in codes):
        raise ValueError('{!r} is not a quoted pair - USDZAR or USD/ZAR'.format(pair))
    return codes[0].upper(), codes[1].upper()


def timestamp(value):
    """A wire-form date as a `pd.Timestamp` - `{'.Timestamp': ...}`, a plain ISO string, or one
    already parsed."""
    import pandas as pd
    if isinstance(value, dict) and '.Timestamp' in value:
        value = value['.Timestamp']
    return pd.Timestamp(value)


def pair_convention(market, calendars, pair):
    """`(days, count, settle)`, the spot date a deal on `pair` counts on `market` and the job's
    `calendars` (`instruments.spot_convention`), None at no days."""
    from . import bootstrappers
    return bootstrappers.OptionQuoteFamily.spot_convention(
        [utils.Factor('FxRate', (currency,)) for currency in pair], market_data(market), None,
        calendars)


def spot_date(day, convention):
    """The spot date of a deal dealt on `day` under a pair's spot `convention` (`pair_convention`),
    `day` itself where it counts none."""
    import pandas as pd
    return day + pd.Timedelta(days=int(utils.spot_lag(day, convention, [0])[0])) \
        if convention else day


def tenor_dates(base_date, expiry, convention):
    """`(Expiry_Date, Delivery_Date)` of a tenor dealt on `base_date`, in a deal's wire form, as the
    FX market dates it under the pair's spot `convention` (`pair_convention`, None counting none).

    A month or year tenor delivers on the base date's spot date plus the tenor, modified following
    on the pair's joint calendar - from a spot date on its month's last business day, on the
    target month's last - and expires on the day whose spot date that is, counted back. A day or
    week tenor expires on the base date plus its days rolled onto a weekday other than 1 January,
    and an ISO date is a broken expiry as stated; each delivers on its spot date.

    A tenor is read through `utils.parse_period`, the grammar a job's date grid is read with.
    Anything else refuses by name - an unparsed tenor landing on the base date is a zero-day
    option - and so does an expiry ON or BEFORE the base date: nothing is left to price and every
    premium the recipe quotes would be a premium for no optionality.
    """
    import numpy as np
    import pandas as pd
    days, count, settle = convention or (0, np.busdaycalendar(), np.busdaycalendar())

    def rolled(day, offset, roll, calendar=settle):
        return pd.Timestamp(np.busday_offset(
            np.datetime64(day, 'D'), offset, roll, busdaycal=calendar))

    def month_end(day):
        return rolled(day + pd.offsets.MonthEnd(0), 0, 'backward')

    base = pd.Timestamp(base_date).normalize()
    try:
        offset = utils.parse_period(str(expiry))
    except ValueError:
        offset = None
    if offset is None:
        try:
            expires = pd.Timestamp(expiry)
        except (ValueError, TypeError):
            raise ValueError('{!r} is not a tenor (3M, 1Y) or a date'.format(expiry))
        delivers = spot_date(expires, convention)
    elif set(offset.kwds) <= {'days', 'weeks'}:
        landed = base + offset
        expires = rolled(landed, 0, 'forward', np.busdaycalendar(holidays=[
            '{}-01-01'.format(year) for year in (landed.year, landed.year + 1)]))
        delivers = spot_date(expires, convention)
    else:
        start = spot_date(base, convention)
        delivers = month_end(start + offset) if start == month_end(start) else rolled(
            start + offset, 0, 'modifiedfollowing')
        expires = rolled(delivers, -days, 'forward', count)
    if expires <= base:
        raise ValueError('an expiry of {!r} is {} - on or before the base date {}, where there is '
                         'no optionality left to quote'.format(
                             expiry, expires.strftime('%Y-%m-%d'), base.strftime('%Y-%m-%d')))
    return tuple({'.Timestamp': day.strftime('%Y-%m-%d')} for day in (expires, delivers))


def fixing_grid(base_date, expiry, frequency, convention):
    """An accrual deal's fixing SCHEDULE, in the wire form both declarations read.

    `[[fixing, settlement, observed], ...]` - the row shape `TARF_ExpiryDates` and
    `Accumulator_ExpiryDates` share, untagged, with no observed fixing because a quote is struck
    today. The k-th fixing is the expiry of the vanilla `k x frequency` long and settles on
    that vanilla's delivery (`tenor_dates` under `convention`), up to and including the tenor, so
    the last fixing is the structure's own expiry and each is dated off the base date rather than
    stepped off the one before (31 Jan + 1M + 1M is 28 Mar, not 31 Mar). A day two tenors land on,
    a weekend rolled onto its Monday, is one row: a strip fixes once a day.

    A tenor holding no whole fixing period refuses rather than returning an empty strip, and so
    does a frequency that does not DIVIDE the tenor - the strip would end short of the tenor that
    was quoted while the ticket still said 1Y.
    """
    import pandas as pd
    try:
        period = utils.parse_period(str(frequency)).kwds
    except ValueError:
        raise ValueError('{!r} is not a fixing frequency - 1M, 3M, 1W'.format(frequency))
    last, rows, step = timestamp(tenor_dates(base_date, expiry, convention)[0]), [], 1
    while True:
        fixing, settles = tenor_dates(base_date, utils.offset_string(
            pd.DateOffset(**{unit: n * step for unit, n in period.items()})), convention)
        if timestamp(fixing) > last:
            break
        if not rows or rows[-1][0] != fixing:
            rows.append([fixing, settles, None])
        step += 1
    if not rows:
        raise ValueError('a {} tenor holds no {} fixing - the strip would be empty and the '
                         'structure would price at nothing'.format(expiry, frequency))
    if timestamp(rows[-1][0]) != last:
        raise ValueError(
            'a {0} tenor is not a whole number of {1} periods - the last fixing would be {2} '
            'rather than {3}, so the strip would end SHORT of the {0} that was quoted and the '
            'deal\'s Expiry_Date and its two-way spread would both be read off {2}. Quote a '
            'fixing frequency that divides the tenor, or quote the broken expiry {2} '
            'directly'.format(expiry, frequency, rows[-1][0]['.Timestamp'],
                              last.strftime('%Y-%m-%d')))
    return rows


def stated(params, key):
    """Whether a ticket STATES a parameter - ONE predicate, for selecting a variation and for
    completing the parameters alike.

    A blank is not a statement. A front end round-tripping an unfilled Float sends 0.0 and the
    store publishes `"value": ""` for every required field, so a level arriving empty is a level
    nobody named rather than a level contradicting the one that was; and a rate of zero is not a
    rate. Two predicates twenty lines apart make a ticket stated for one and unstated for the other.
    """
    return bool(params.get(key))


def client_buys(params, side):
    """Which side of the pair the ticket says the CLIENT buys - 'base', 'quote', or `None` where it
    states no direction at all.

    A stated currency is one of the pair's two sides or it is not a direction on this pair, and the
    two stated together ARE the two sides: buying and selling one currency is not a trade.
    """
    sides = {currency: name for name, currency in side.items()}
    buys = None
    for field, bought in ((Structure.BUY_CURRENCY, True), (Structure.SELL_CURRENCY, False)):
        if not stated(params, field.name):
            continue
        # read as `split_pair` reads the pair it is checked against, off the same ticket
        currency = str(params[field.name]).strip().upper()
        if currency not in sides:
            raise ValueError('{} {!r} is not a side of {}{} - the client deals the two currencies '
                             'of the pair being quoted'.format(
                                 field.name, currency, side['base'], side['quote']))
        named = sides[currency] if bought else schema.flipped(Variation.BUYS, sides[currency])
        if buys is not None and buys != named:
            raise ValueError('a client cannot buy {0} and sell {0} - buy_currency and '
                             'sell_currency are the two sides of {1}{2}'.format(
                                 currency, side['base'], side['quote']))
        buys = named
    return buys


def variation_for(structure, params):
    """Which variation of `structure` a ticket means, as `(name, Variation)` - `(None, None)` for a
    structure declaring one form only.

    ONE rule for every structure: the variation is the UNIQUE one consistent with everything the
    ticket states. A stated direction fixes which side of the pair the client buys and admits the
    variations serving it; a stated parameter that is some variation's OWN admits the variations
    declaring it. So a level word alone selects where the forms differ in one, a direction alone
    selects where they do not, and stating both means stating them consistently. NOTHING consistent
    refuses naming what contradicts what and MORE than one refuses naming what to state, a
    structure quoted on the desk's guess of which way round it went being a booking nobody agreed.
    """
    variations = getattr(structure, 'variations', None)
    if not variations:
        return None, None
    side = dict(zip(Variation.BUYS.values, split_pair(params['pair'])))
    buys = client_buys(params, side)
    own = {name: {f.name for f in variation.fields} for name, variation in variations.items()}
    given = {key for keys in own.values() for key in keys if stated(params, key)}
    found = [name for name, variation in variations.items()
             if (buys is None or variation.buys == buys) and given <= own[name]]
    if len(found) == 1:
        return found[0], variations[found[0]]
    if found:
        levels = sorted(set().union(set(), *(own[name] for name in found)))
        raise ValueError('{}: state {}which currency the client buys, {} or {} - it deals as '
                         '{}'.format(structure.__name__,
                                     'the {}, or '.format(' or the '.join(levels)) if levels
                                     else '', side['base'], side['quote'], ' or '.join(found)))
    if buys is None:
        raise ValueError('{}: no variation of it states {} together - {}'.format(
            structure.__name__, ' and '.join(sorted(given)),
            ', '.join('{} states {}'.format(name, ', '.join(sorted(keys)) or 'no level of its own')
                      for name, keys in own.items())))
    dealt = [name for name, variation in variations.items() if variation.buys == buys]
    takes = sorted(set().union(set(), *(own[name] for name in dealt)))
    raise ValueError(
        '{}: a client selling {} and buying {} deals {}, which states {}, not {}. buy_currency and '
        'sell_currency are the CLIENT\'s own side of the trade - not the desk\'s, and not the side '
        'the notional is quoted in'.format(
            structure.__name__, side[schema.flipped(Variation.BUYS, buys)], side[buys],
            ' or '.join(dealt) or 'nothing at all', ', '.join(takes) or 'no level of its own',
            ', '.join(sorted(given.difference(takes)))))


def declared(structure, params):
    """`params` completed by the structure's OWN declared defaults, or a refusal naming what
    `schema.validate_block` says they must state, else what `schema.stated_messages` says of them.

    Almost every parameter is required, declaring no default - a strike a client did not name is a strike nobody
    agreed - and the SELECTED variation's own are required exactly as the shared ones are, here,
    before a quote is hashed or a leg is built. A market CONVENTION is the exception, and the
    number belongs on the `F` descriptor where `describe_structure` publishes it rather than in a
    `.get` inside the runner. A SELECTOR is neither: it chooses a form rather than filling a leg,
    so it is never defaulted into the parameters the quote reports back.

    A parameter NO form of the structure takes refuses by name against the roster it does: a
    gearing misspelt is a strip quoted at the default gearing nobody agreed, and silence is what
    makes that invisible. A selector is exempt only where the structure DECLARES one - there is
    nothing to select on a structure dealt one way. One belonging to another VARIATION is not
    unknown: stated, it is the selection rule's to refuse in its own words; blank, it is the slot a
    front end sent back and it is DROPPED, so it rides neither the parameters the quote reports,
    nor the id they are hashed into, nor the pending file, nor the ticket.
    """
    fields = list(structure.fields)
    # what the ticket states is `stated`'s, a level posted 0.0 being a blank here
    ticket = {key: value for key, value in params.items() if stated(params, key)}
    if not schema.validate_block(fields, ticket):
        variation = variation_for(structure, params)[1]
        fields += variation.fields if variation else []
    others = {f.name for form in getattr(structure, 'variations', {}).values()
              for f in form.fields}.difference(f.name for f in fields)
    refused = (schema.validate_block(fields, ticket)
               or schema.stated_messages(structure.__name__, fields, params, others))
    if refused:
        raise ValueError('; '.join(refused))
    completed = schema.declared_block([f for f in fields if f not in structure.SELECTORS], params)
    return {key: value for key, value in completed.items()
            if stated(params, key) or key not in others}


def spot_model(book, deal_type, underlying, settlement, model):
    """Pin `model` on `deal_type` where THIS book carries a calibration for the leg's pair.
    Returns the leg's note, or `None` when the model was pinned.

    The switch is a `Valuation Configuration` entry per deal TYPE, and the parameters resolve by
    naming convention off the pair's NON-BASE token - `utils.spot_model_currency`, the rule the
    engine's own lookup takes - so the check here and that lookup are one key. It has to be made
    here: the switch on with the factor absent raises inside the engine's dependency loop, which
    SKIPS the deal and logs an ERROR, so the quote would return its only leg priced at nothing.

    A CROSS is keyed `<later>.<earlier>` alphabetically, one law per pair of currencies however
    a desk spells its surface.

    THE BOOK'S OWN SWITCH WINS. A book that already declares `SpotModel` for this deal type is
    marked under that family whatever the runner would have pinned, so the presence check and the
    note are taken on the family the ENGINE will look up - a leg priced under a book's own pin and
    noted lognormal is a note disagreeing with the number beside it.

    Writes IN PLACE on the document the runner holds; every pricing deep-copies it through `alone`,
    so one write reaches every iterate of the solve.
    """
    market = book.market()
    model, factor, pinned = priced_under(market, deal_type, underlying, settlement, model)
    if factor in market_data(market):
        valuation_entry(book.document, market, deal_type)['SpotModel'] = model
        return None
    pair = '{}.{}'.format(underlying, settlement)
    return ('{} - this book carries no {} calibration for {}: a spot model is keyed off the pair, '
            'so this leg looked up {}. Calibrating the {} spot model for {} fits it, and it prices '
            'the smile along the path'.format(
                'SKIPPED, this book pinning {} itself'.format(model) if pinned
                else "priced lognormal, every fixing's vol the surface read at the strike at "
                     "that fixing's tenor, not the at-the-money term structure",
                model, pair, factor, model, pair))


def priced_under(market, deal_type, underlying, settlement, model=None):
    """`(family, factor, pinned)` - which spot model prices `deal_type` on the pair `underlying`
    in `settlement` on the book `market` is the market of: the type's own `SpotModel` where the
    book pins one (`pinned`), else `model`, a quote's, and the parameters it looks up by the
    engine's own key; `(None, None, False)`, the lognormal reading, where neither names one."""
    standing = pinned_model(market, deal_type)
    family = standing or model
    if family is None:
        return None, None, False
    return family, utils.spot_model_factor(family, utils.spot_model_currency(
        underlying, settlement, base_currency(market))), bool(standing)


def pinned_model(market, deal_type):
    """The spot model the book `market` is the market of pins `deal_type` to in its `Valuation
    Configuration`, None where it pins none."""
    return (market['Valuation Configuration'].get(deal_type) or {}).get('SpotModel')


def priced_by(market, deal):
    """Which spot model prices the FX deal `deal` on the book `market` is the market of, in words
    (`priced_under`): under the family the book pins where it carries its parameters, lognormal
    where it pins none, at nothing where it carries none; None where the type takes no spot model."""
    kind = deal.get('Object')
    if set(getattr(schema.deal_class(kind), 'spot_models', ())) <= {'None'} or (
            'Underlying_Currency' not in deal):
        return None
    family, factor, _ = priced_under(market, kind, deal['Underlying_Currency'], deal['Currency'])
    if family in (None, 'None'):
        return 'priced lognormal'
    return 'priced under {}'.format(family) if factor in market_data(market) else (
        'priced at nothing - this book pins {} on {} and carries no {}, so the deal is '
        'skipped'.format(family, kind, factor))


def valuation_entry(document, market, deal_type):
    """The `Valuation Configuration` entry for `deal_type` that `document`'s explicit block states,
    stated there first as `market`'s own where it states none: the block's entry replaces a file's
    whole, so an option written into it keeps every other option the type carries."""
    return document['Calc']['MergeMarketData']['ExplicitMarketData'].setdefault(
        'Valuation Configuration', {}).setdefault(
            deal_type, dict(market['Valuation Configuration'].get(deal_type) or {}))


def pin_models(document, deal, pinned):
    """`pinned` merged into a document's `Valuation Configuration`, per deal TYPE, in place.

    The booking half of a quote's pins: an approval carries the quote's own pins onto the BOOK, so
    a leg dealt under a spot model re-marks under it. Merged per type and per key rather
    than assigned, because the block is the whole book's and a quote owns only what it pinned.

    REFUSES where a pinned model's parameters are no longer on the book. A switch pinned over a
    factor since dropped raises inside the engine's dependency loop - the deal skipped, an ERROR
    logged, the trade marked at nothing - which is the outcome this pin exists to prevent.
    """
    market = market_of(document)
    factors = market_data(market)
    base = base_currency(market)
    for leg in deal.get('Children') or []:
        block = leg['Instrument']['.Deal']
        entry = pinned.get(block.get('Object'))
        if not entry:
            continue
        # the SAME token rule the engine's lookup takes, or the approval checks a key the engine
        # will not ask for
        token = utils.spot_model_currency(
            block['Underlying_Currency'], block['Currency'], base)
        factor = utils.spot_model_factor(entry['SpotModel'], token)
        if factor not in factors:
            raise ValueError(
                'this quote was priced under {} and the book no longer carries {} - booking the '
                'switch would skip the deal at the next valuation and mark it at nothing. Re-run '
                'the {} calibration for {}, or re-quote'.format(
                    entry['SpotModel'], factor, entry['SpotModel'], token))
    for deal_type, entry in pinned.items():
        valuation_entry(document, market, deal_type).update(entry)


def market_of(document, parses=None, context=None):
    """The market `document` prices on, in the wire form an explicit block holds: the sections of
    the file it names with its explicit block merged over them, as the loaded config carries them,
    its deals not loaded and `Correlations` left out. `parses` is a store of the files' parses that
    outlives the call (`Context.cached`), and `context` a new one to load on - one reading what a
    recorded run read (`spine.reading`) - where it is not a context of its own."""
    from . import Context
    from .config import CustomJsonEncoder, as_json
    calc = {key: value for key, value in document['Calc'].items() if key != 'Deals'}
    params = (context or Context()).load_json(
        (json.dumps({'Calc': calc}, cls=CustomJsonEncoder), 'market'),
        parses=parses).current_cfg.params
    # no reader asks the simulation's correlations, a file's largest section by far
    return as_json({name: section for name, section in params.items() if name != 'Correlations'})


def market_data(market):
    """The `Price Factors` of a `market_of`, or a refusal naming what a quote needs them for."""
    if not market['Price Factors']:
        raise ValueError('the book carries no Price Factors - a quote reads the spot off them to '
                         'bracket its solves')
    return market['Price Factors']


def engine_spot(market, underlying_currency, settlement_currency):
    """Today's rate on the DEAL's axis: units of `Currency` per unit of `Underlying_Currency`, the
    quoted cross (`utils.quoted_crosses`). It is the seed and the bracket centre for a strike
    solve; no price is taken from it. A rate the market carries no block for, or whose block
    states no spot yet, is refused by name."""
    factors = market_data(market)
    for currency in (underlying_currency, settlement_currency):
        name = 'FxRate.{}'.format(currency)
        if not factors.get(name, {}).get('Spot'):
            raise ValueError('{} {} - a {} quote cannot be struck on this book'.format(
                name, 'states no spot yet' if name in factors else 'is missing', currency))
    return utils.quoted_crosses(factors, settlement_currency)[underlying_currency]


def margin_value(book, margin):
    """A declared sales margin as money in the currency the legs price in, or `None` for no margin.

    `{'amount': 50000.0, 'currency': 'ZAR'}` is what a desk charges: an AMOUNT and the currency it
    is stated in, which need not be a currency of the pair. It crosses to the run's reporting
    currency on the ratio of the two `FxRate.<ccy>.Spot` blocks this document carries - the same
    read every strike bracket takes, off the same document a live tick has already moved, so the
    margin converts at the market the quote is struck on. A currency the book carries no rate for
    refuses by name, since a margin nobody can value is a price nobody can quote.

    The reporting currency is the `Calculation` block's, which is what every premium here is in,
    falling back to the book's base where a calculation states none.
    """
    if margin is None:
        return None
    try:
        amount, currency = float(margin['amount']), str(margin['currency']).upper()
    except (KeyError, TypeError, ValueError):
        raise ValueError("a margin is {{'amount': 50000.0, 'currency': 'ZAR'}} - an amount and the "
                         'currency it is stated in, not {!r}'.format(margin)) from None
    book = Loads.of(book)
    market = book.market()
    pricing = reporting_currency(book.document)
    return {'amount': amount, 'currency': currency, 'pricing_currency': pricing,
            'value': amount * engine_spot(market, currency, pricing)}


def base_currency(market):
    """The reporting currency every `FxRate.<ccy>.Spot` in a `market_of` is quoted in - the engine's
    own where nothing states one, as the engine prices."""
    return market['System Parameters']['Base_Currency']


def reporting_currency(document):
    """The currency `document` reports in, which every premium it prices is in: its
    `Calculation.Currency`, None where it states none, which every run of it refuses by name."""
    return document['Calc']['Calculation'].get('Currency')


def crossed_spots(base, crosses):
    """`{currency: spot}` for live market crosses on the engine's axis - the exact inverse of
    `engine_spot`.

    `crosses` is `{PAIR: value}` as the MARKET quotes each one - `'USDZAR': 16.31` is ZAR per USD.
    `FxRate.<ccy>.Spot` is one unit of that currency in `base` units, so a cross pins the leg the
    base does not: against a USD base, USDZAR is `ZAR` at 1/16.31 and `USD` stays 1.0. A pair
    NEITHER of whose legs is the base refuses by name rather than being triangulated - inventing a
    leg is a market view, not a tick.
    """
    spots = {}
    for pair, cross in sorted(crosses.items()):
        left, right = split_pair(pair)
        if right == base:
            spots[left] = float(cross)
        elif left == base:
            spots[right] = 1.0 / float(cross)
        else:
            raise ValueError('{} prices neither of its legs against {} - a live spot is written '
                             "against the book's own base currency".format(pair, base))
    return spots


def with_live_spots(document, crosses):
    """Live market crosses (`crossed_spots`) written onto the document's `FxRate.<ccy>.Spot`
    blocks, IN PLACE - the only thing a quote ever takes off a terminal.

    A spot is `bind='value'` data, so this moves a number on a block the market already carries,
    written into the explicit block as what moved, and never authors one. The caller owns the copy.
    Returns `{currency: spot}` for what it wrote.
    """
    market = market_of(document)
    factors = market_data(market)
    stated = document['Calc']['MergeMarketData']['ExplicitMarketData'].setdefault(
        'Price Factors', {})
    written = crossed_spots(base_currency(market), crosses)
    for currency, spot in written.items():
        name = 'FxRate.{}'.format(currency)
        if name not in factors:
            raise ValueError('{} is missing - a live spot moves a block the book already carries, '
                             'it does not author one'.format(name))
        stated[name] = dict(factors[name], Spot=spot)
    return written


def prices_block(surface):
    """The `Market Prices` block `surface` is bootstrapped from, and quoted two-way on."""
    return '{}Prices.{}'.format(Structure.SURFACE, surface)


def quote_points(market, surface):
    """The quotes `surface` was built from - `bootstrappers.FXVol.used` over the `FXVolPrices`
    block, each row completed by its declarations, and empty where the book carries no such block
    at all.

    One reader for the pillar-keyed halves and the skew's own rebuild: a spread charged off a row
    the surface was not built from is a spread charged on nothing, and `Use` holds a quote out of
    the quote layer for the same reason it holds one out of the bootstrap.
    """
    from . import bootstrappers
    block = (market['Market Prices'].get(prices_block(surface)) or {}).get('instrument')
    return bootstrappers.FXVol.used(block, prices_block(surface)) \
        if block and block.get('Points') else []


def quote_two_way(market, surface):
    """EVERY quoted pillar's half-spread for `surface`, keyed by the descriptor `dV/dq` reports
    that quote under - `{'ATM 1': 0.002, 'RR 0.25 1': 0.001, ...}`, in the surface's own vol units,
    and empty where the block carries no two-way at all.

    A PILLAR is the unit and nothing is interpolated: a bucket IS a quoted pillar or it is not a
    bucket, and both readers here - the charge a quote levies and the residual the risk step prices
    - deal that pillar's own risk at that pillar's own spread.

    A row missing either side is not a two-way and is skipped; a CROSSED one reads zero-wide rather
    than negative, a stale bid through a live offer being a broken print a desk must never pay a
    client for.

    The descriptor comes from `bootstrappers.FXVol`, so these keys are the ones the bootstrap's
    leaves are published under; a second copy of the naming rule would drift into silently pricing
    no bucket at all.
    """
    from . import bootstrappers
    halves = {}
    for point in quote_points(market, surface):
        bid, ask = point.get('Quoted_Bid'), point.get('Quoted_Ask')
        if bid is None or ask is None:
            continue
        halves[bootstrappers.FXVol.descriptor(point)] = max(
            0.0, 0.5 * (float(ask) - float(bid)))
    return halves


def leg_vega(book, leg, surface):
    """`(vega, source, note)` for one leg at its own terms: `{descriptor: dV/dq}` in the quote
    coordinates the two-way is quoted in, where that reading came from, and the leg's note.

    ONE first-order greeks run over the leg ALONE against the book, on the CLIENT's paper, exactly
    as `run_price` values it - so the vega priced and the premium quoted are the same deal at the
    same terms. The PIN decides which book that run is made against: a leg walking a fitted law
    reads nothing off the written surface and would publish no quote leaves, so the quote's pin and
    the book's are dropped on the leg's copy straight away - the LOGNORMAL reading of the same leg
    at the same terms, the vega a desk would deal in the quotes it trades - rather than after a run
    whose emptiness the pin already predicts. A leg no reading reaches carries no vega, and its NOTE
    says so: a quote that charged nothing on a leg must not report a spread it did not levy.
    """
    run, kind = alone(book.document, leg.deal)[0], leg.deal['Object']
    market = book.market()
    pinned = 'SpotModel' in (market['Valuation Configuration'].get(kind) or {})
    if pinned:
        del valuation_entry(run, market, kind)['SpotModel']
    vega = vol_risk(book._replace(document=run), [], surface)
    return (vega, 'lognormal reading' if pinned else 'surface', leg.note) if vega \
        else (None, None, ' '.join(filter(None, (
            leg.note, 'the two-way could not reach this leg - neither the surface nor a lognormal '
                      'reading of it shows an FX vol quote sensitivity, so no spread was '
                      'charged on it'))))


#: What a quote says of a leg whose vega `leg_vega` read lognormal, its law being a fitted one.
UNSURFACED = ("the {} leg is priced under a fitted spot model, which reads nothing off the "
              "surface's quotes, so the risk the quote measures shows no vega to the surface from "
              'it, and its spread is charged on a lognormal reading of the same leg')


def spread_block(vega, source, halves, scale=1.0):
    """What a leg's row says about the two-way: `{spread_charge, spread_source, spread}`.

    `spread` is one row per quoted pillar - `{pillar, vega, half, cost}`. `half` is the MARKET's own
    half-spread, the same number `risk.buckets` prices a residual at, and `cost` is `scale` times
    `|vega| x half`: money, what the desk charged to deal that pillar's risk. A policy's tightening
    lives in `risk.scale` and in the money, never in the quote it is a fraction of.

    The ABSOLUTE value is the whole ruling - a pillar's side follows the RISK the leg leaves rather
    than the leg's Buy_Sell label, so a geared strip short vol at every ATM pillar pays the spread
    instead of being paid it, and a put's risk reversal is charged on its own side.

    A leg with no vega carries nothing at all rather than a zero.
    """
    if vega is None:
        return {'spread_charge': None, 'spread_source': None, 'spread': None}
    rows = [{'pillar': pillar, 'vega': vega.get(pillar, 0.0), 'half': half,
             'cost': scale * abs(vega.get(pillar, 0.0)) * half}
            for pillar, half in sorted(halves.items())]
    return {'spread_charge': sum(row['cost'] for row in rows), 'spread_source': source,
            'spread': rows}


class Materialized(object):
    """One leg turned into a deal: the wire block, its role, and how its axis relates to the quoted
    one - which is what lets the runner report a solved strike back in market terms."""
    __slots__ = ('role', 'deal', 'inverted', 'note')

    def __init__(self, role, deal, inverted, note=None):
        self.role, self.deal, self.inverted = role, deal, inverted
        # what the runner had to decide about this leg that the client would not otherwise see
        self.note = note

    def to_market(self, engine_strike):
        """An engine-axis strike as the client reads it."""
        return 1.0 / engine_strike if self.inverted else engine_strike


def materialize(structure, params, book, reference=None):
    """Every leg of `structure` as a wire-form deal, in declaration order.

    The shared block comes from the parameters - the two currencies off the pair, the surface named
    for it, the settlement currency's own curve discounting, the notional as the underlying amount,
    the base date as the trade date, and the expiry and, on a leg with one expiry, the delivery its
    tenor dates (`tenor_dates`) - and carries what the leg's type declares of it. A type declaring
    no `Underlying_Amount` is PAID in its notional, so `notional_currency` settles it and the other
    side is its underlying. Then the leg's pinned block, then its slots. Strike-like slots and
    `Option_Type` cross to the engine axis together, exactly once, here. The legs are the ones
    `structure.dealt` says the ticket deals; with a `reference`, each is named `<reference>_<role>`.

    An ACCRUAL leg is furnished the same way plus a schedule - see `furnish_accrual`. It may WRITE
    to the book's document to pin the spot model on the deal type, so the caller owns the copy
    exactly as it does for `with_live_spots`.

    THE PAIR IS THE BOOK'S. A surface is quoted one way round and the legs name it as the book
    carries it, the engine reading the axis off that name, so a ticket may state the pair either
    way; one the book quotes no surface for refuses here, naming the pairs it does. A notional is a
    positive amount - which side the desk is on is the structure's own statement, not the sign.
    """
    params = declared(structure, params)
    base, quote_ccy = split_pair(params['pair'])
    named = str(params['notional_currency']).upper()
    if named not in (base, quote_ccy):
        raise ValueError('notional_currency {!r} is not a side of {}'.format(
            named, params['pair']))
    notional = float(params['notional'])
    if notional <= 0.0:
        raise ValueError('a notional is a positive amount, not {:g} - the side the desk takes is '
                         "the structure's own".format(notional))
    book = Loads.of(book)
    context = book.context()
    market = market_of(book.document, context=context)
    factors = market_data(market)
    family = Structure.SURFACE + '.'
    spellings = ('{}.{}'.format(base, quote_ccy), '{}.{}'.format(quote_ccy, base))
    surface = next((pair for pair in spellings if family + pair in factors), None)
    if surface is None:
        raise ValueError('{} is not a pair this book quotes - it carries {}'.format(
            params['pair'], ', '.join(name.split('.', 1)[1].replace('.', '')
                                      for name in sorted(factors)
                                      if name.startswith(family)) or 'no FX surface'))
    base_date = timestamp(book.document['Calc']['Calculation']['Base_Date'])

    out = []
    furnished = ('FXOptionDeal', 'FXBarrierOption', 'FXTARFOptionDeal', 'FXAccumulatorOptionDeal',
                 'FXRangeAccrualDeal')
    variation = variation_for(structure, params)[1]
    for position, leg in enumerate(structure.dealt(
            variation.legs if variation else structure.legs, params)):
        if leg.deal_type not in furnished:
            raise ValueError('{}: the runner furnishes {} and the accrual deals {}, not {}'.format(
                leg.role, ', '.join(t for t in furnished if not accrues(t)),
                ', '.join(t for t in furnished if accrues(t)), leg.deal_type))
        takes = schema.declared_fields(schema.deal_class(leg.deal_type))
        # an option is ON its notional, which is its underlying; a type declaring no
        # Underlying_Amount is PAID in its notional, which then settles it
        underlying = named if 'Underlying_Amount' in takes else (
            quote_ccy if named == base else base)
        settlement = quote_ccy if underlying == base else base
        # the quoted axis is the deal's own only when its underlying is the pair's BASE currency
        inverted = underlying == quote_ccy
        seed = engine_spot(market, underlying, settlement)
        # the convention reads both of the pair's rates, which `engine_spot` has just found
        convention = pair_convention(market, context.current_cfg.holidays, (base, quote_ccy))
        expires, delivers = tenor_dates(base_date, params['expiry'], convention)
        shared = {'Currency': settlement, 'Discount_Rate': utils.own_curve_name(settlement, factors),
                  'Underlying_Currency': underlying, 'Underlying_Amount': notional,
                  'FX_Volatility': surface, 'Expiry_Date': expires,
                  'Trade_Date': {'.Timestamp': base_date.strftime('%Y-%m-%d')}}
        if not accrues(leg.deal_type):
            shared['Delivery_Date'] = delivers
        # a deal block is the field dict the pricer reads, so it carries what its type declares
        deal = dict({key: value for key, value in shared.items() if key in takes},
                    Object=leg.deal_type)
        deal.update(leg.pinned)
        for field, slot in leg.slots.items():
            if slot not in params:
                raise ValueError('{}: leg {} needs the {!r} parameter'.format(
                    structure.__name__, leg.role, slot))
            value = float(params[slot])
            deal[field] = 1.0 / value if inverted and field in (
                'Strike_Price', 'Barrier_Price') else value
        # senses and directions convert AFTER pinned and slots merge, so a structure letting the
        # client choose either still crosses the axis exactly once
        market_type = deal.get('Barrier_Type')
        if inverted:
            # a call on the pair is a put on the quote currency
            deal = crossed(leg.deal_type, deal)
        # a level the CLIENT stated must sit on the LIVE side of its own direction, both being on
        # the engine axis by now, and a level ON the spot is through it already - the pricer's own
        # survival is strict both ways. A SOLVED level is the recipe's, bracketed on that side
        if 'Barrier_Price' in leg.slots and not (
                deal['Barrier_Price'] > seed if deal['Barrier_Type'].startswith('Up')
                else deal['Barrier_Price'] < seed):
            raise ValueError(
                '{}: a {} at {:g} is the wrong side of the market SPOT {:g}, which is what this is '
                'checked against - an Up level is quoted above the spot and a Down one below it, '
                'and a level on it is through already. State one the pair has to travel to, or '
                'quote the structure the other way round'.format(
                    leg.role, market_type,
                    1.0 / deal['Barrier_Price'] if inverted else deal['Barrier_Price'],
                    1.0 / seed if inverted else seed))
        # an unsolved strike still has to be a number the splice can price - the solve replaces it
        if 'Strike_Price' in takes:
            deal.setdefault('Strike_Price', seed)
        if leg.deal_type == 'FXBarrierOption':
            # the direction is the structure's own statement: the Instrument declaration's default
            # would ride the axis unflipped, so a barrier leg that names none refuses
            if 'Barrier_Type' not in deal:
                raise ValueError('{}: barrier leg {} declares no Barrier_Type'.format(
                    structure.__name__, leg.role))
            # and an unsolved barrier has to be a number on the live side of its own direction,
            # read off the ENGINE axis the type now sits on
            deal.setdefault('Barrier_Price',
                            seed * (0.75 if deal['Barrier_Type'].startswith('Down') else 1.25))
        note = furnish_accrual(structure, deal, params, book, base_date, underlying, inverted,
                               position, convention) if accrues(leg.deal_type) else None
        if reference:
            deal.update(Reference='{}_{}'.format(reference, leg.role), Structure_Reference=reference)
        out.append(Materialized(leg.role, deal, inverted, note))
    return out


def accrues(deal_type):
    """Whether `deal_type` observes a fixing SCHEDULE - an accrual leg - rather than one expiry,
    whose table holds the expiry's own print."""
    observes = schema.OBSERVES.get(deal_type)
    return observes is not None and observes.table is not None and observes.expires is None


def furnish_accrual(structure, deal, params, book, base_date, underlying, inverted, position,
                    convention):
    """The rest of an accrual leg - the `position`-th the ticket deals: its fixing strip, its
    notionals or its range, and the one axis question a strip asks that a single expiry does not.
    Returns the leg's note.

    THE SCHEDULE. `fixing_grid` grows it from the tenor and `fixing_frequency` under the pair's spot
    `convention`, and it is filed under the table the deal declares it observes, no row stating a
    `Value`, none having printed. `FXTARFOptionDeal` also declares an `Expiry_Date`, set to the
    LAST SETTLEMENT rather than to the tenor. A type declaring a `Settlement_Date` pays the whole
    strip once, on that last settlement, and its table holds each fixing without its settlement.

    THE NOTIONALS. `Underlying_Amount` is the notional per fixing, already in `notional_currency`;
    `LeverageNotional`, on a type declaring it, is `leverage` times it. Neither has an axis:
    `notional_currency` IS the underlying, and a gearing is a pure ratio.

    THE RANGE. A type declaring `Lower_Barrier` and `Upper_Barrier` takes them from the structure's
    tier at `position` (`tier`), crossed where the leg is inverted - the reciprocal of a floor is
    a cap, so the two swap - and its `Payoff` per fixing is the notional times the tier's increment
    in percent a year times the ACT/365 years to the last fixing, over the fixings.

    THE TARGET does not cross. It is a sum of DIFFERENCES, and `1/S - 1/K` is not the reciprocal of
    `S - K`, so no number in reciprocal units means the same accrual cap. `InvertedTarget` is not
    the answer either - it moves the whole fixing onto the reciprocal of the deal axis, a different
    product (0.77% apart in the solved strike on the gate's book) - so it is False on every leg the
    runner builds and a TARF quoted on the pair's QUOTE currency REFUSES by name, in this function's
    FIRST statement, since a refusal firing later has already written the block the caller holds. An
    accumulator has no target and crosses freely.

    THE MODEL. `spot_model` pins the structure's `spot_model` where the book carries a calibration
    for this leg's PAIR, and hands back the note where it does not; a type whose `spot_models`
    admit no such model has nothing to pin and no note.
    """
    if inverted and deal['Object'] == 'FXTARFOptionDeal':
        raise ValueError(
            'a target redemption forward is quoted on the pair\'s BASE currency: the target is '
            'an accrual cap in the pair\'s own units, the deal accrues on the axis its notional '
            'puts it on, and a sum of differences has no reading on the reciprocal - '
            '{} would cap a move nobody quoted'.format(underlying))
    cls = schema.deal_class(deal['Object'])
    takes = schema.declared_fields(cls)
    schedule = fixing_grid(base_date, params['expiry'], params['fixing_frequency'], convention)
    table = schema.OBSERVES[deal['Object']].table
    if 'Settlement_Date' in takes:
        deal[table] = [[fixing, None] for fixing, _, _ in schedule]
        deal['Settlement_Date'] = dict(schedule[-1][1])
    else:
        deal[table] = schedule
    if 'LeverageNotional' in takes:
        deal['LeverageNotional'] = float(params['leverage']) * float(params['notional'])
    if 'Lower_Barrier' in takes and 'Upper_Barrier' in takes:
        floor, cap, increment = structure.tier(params, position)
        lower, upper = (cap, floor) if inverted else (floor, cap)
        deal['Lower_Barrier'], deal['Upper_Barrier'] = [
            None if level is None else 1.0 / level if inverted else level
            for level in (lower, upper)]
        years = (timestamp(schedule[-1][0]) - base_date.normalize()).days / 365.0
        deal['Payoff'] = None if increment is None else \
            float(params['notional']) * increment / 100.0 * years / len(schedule)
    if deal['Object'] == 'FXTARFOptionDeal':
        deal['Expiry_Date'] = dict(schedule[-1][1])
        # the deal accrues and pays on its OWN axis - see the docstring for what the flag would do
        deal['InvertedTarget'] = False
        # the OTM knock-in this desk does not sell; `> 0.0` is the pricer's own switch
        deal.setdefault('Barrier', 0.0)
    if structure.spot_model not in cls.spot_models:
        return None
    return spot_model(book, deal['Object'], underlying, deal['Currency'], structure.spot_model)


def declared_paths():
    """The inner path count a base valuation DECLARES - one number, read where it is stated."""
    from .calculation import BaseValuation
    return int(schema.declared_defaults(BaseValuation, {})['MCMC_Simulations'])


def thin_paths(calculation):
    """Why a stated inner path count cannot price a simulated leg, or None where it can.

    A block stating nothing takes the declaration's own count and has nothing to answer; one
    stating fewer prices every accumulator, TARF, barrier and autocall on a draw.
    """
    stated, declared = calculation.get('MCMC_Simulations'), declared_paths()
    if stated is None or int(stated) >= declared:
        return None
    return ('Calculation.MCMC_Simulations is {:,} against the {:,} a base valuation declares - at '
            'that count a simulated leg answers a draw rather than a price. A quote prices on the '
            'declared count; the book marks on its own until the field is raised'.format(
                int(stated), declared))


def priced_job(calculation, **edits):
    """A quote's own calculation block: a base valuation at the count the declaration states, or
    the book's own where the book states more."""
    return dict(calculation, Object='BaseValuation', MCMC_Simulations=max(
        int(calculation.get('MCMC_Simulations') or 0), declared_paths()), **edits)


def alone(document, deal):
    """A deep copy of the book carrying only `deal`, plus that deal's path.

    The book's market data, calendars, bootstrappers and calculation block travel; its deal tree
    does not. A deal's own base-valuation row does not depend on its siblings, and a lone deal
    compiles faster per iterate of a solve.
    """
    iterate = copy.deepcopy(document)
    schema.job_children(iterate)[:] = []
    iterate['Calc']['Calculation'] = priced_job(iterate['Calc']['Calculation'])
    return iterate, schema.splice_deal(iterate, deal)


def own_value(out, reference):
    """One deal's own row off a run's `mtm` frame."""
    frame = out['Results']['mtm']
    row = frame[frame['Reference'] == reference]
    if not len(row):
        raise ValueError('{} priced but reported no mtm row'.format(reference))
    return float(row['Value'].iloc[0])


def run_price(book, deal):
    """One leg's value as an ordinary base valuation, which already reports the number."""
    return run_prices(Loads.of(book), [deal])[0]


def run_prices(book, deals):
    """Each of `deals`' own values off ONE base valuation of them together against the book, as
    `alone` prices one: a deal's row does not depend on its siblings. A run that skipped one
    refuses by name (`utils.run_whole`) rather than reading it at zero."""
    iterate = alone(book.document, deals[0])[0]
    for deal in deals[1:]:
        schema.splice_deal(iterate, deal)
    _, out = utils.run_whole(book.context().load_json((json.dumps(iterate), 'quote')).run_job)
    return [own_value(out, deal['Reference']) for deal in deals]


def forward_rate(book, params):
    """The pair's FX forward to the ticket's delivery date in MARKET terms, as the engine prices it:
    one base valuation of a unit of each currency received on that day, discounted on its own
    `FxRate`'s curve, the ratio of the two values."""
    base, quote_ccy = split_pair(params['pair'])
    context = book.context()
    market = market_of(book.document, context=context)
    factors = market_data(market)
    settles = tenor_dates(timestamp(book.document['Calc']['Calculation']['Base_Date']),
                          params['expiry'], pair_convention(market, context.current_cfg.holidays,
                                                            (base, quote_ccy)))[1]
    units = [{'Object': 'FXForwardDeal', 'Reference': 'forward-{}'.format(bought),
              'Buy_Currency': bought, 'Buy_Amount': 1.0,
              'Buy_Discount_Rate': utils.own_curve_name(bought, factors),
              'Sell_Currency': sold, 'Sell_Amount': 0.0,
              'Sell_Discount_Rate': utils.own_curve_name(sold, factors),
              'Settlement_Date': settles}
             for bought, sold in ((base, quote_ccy), (quote_ccy, base))]
    in_base, in_quote = run_prices(book, units)
    return in_base / in_quote


def run_solve(book, leg, field, target, spot, seed=None):
    """`derivus.solve_deal_field` over one leg, bracketed, writing the answer back onto the leg.

    A strike is bracketed around the market spot by `Solve.STRIKE_BRACKET` - `ACCRUAL_BRACKET` for
    a strip - and crossed to the engine axis, where inverting swaps the ends, so they are sorted
    rather than assumed. A BARRIER is bracketed on the side its own type lives on, off the same
    ends. Any other field is left to the secant from its current value, which is exact in two
    pricings for anything the value is affine in. Returns `(solved, premium at the solved value)`.

    `seed` is a root already found for this field on this leg - the mid pass's, where the charge
    then moves the target by a spread's width - and narrows the bracket to `SEED_BRACKET` around it,
    clipped into the full ends so a barrier keeps the side its own type lives on. A narrow bracket
    that does not STRADDLE falls back to the full one and costs one evaluation, so the answer is the
    full bracket's either way. A solve with no seed runs the ends it always did.
    """
    from . import solve_deal_field
    book = Loads.of(book)
    iterate, deal_path = alone(book.document, leg.deal)
    bounds = None
    if field == 'Strike_Price':
        ends = Solve.ACCRUAL_BRACKET if accrues(leg.deal['Object']) else Solve.STRIKE_BRACKET
        bounds = sorted([spot / end if leg.inverted else spot * end for end in ends])
    elif field == 'Barrier_Price':
        # `spot` and the leg's Barrier_Type are both already on the ENGINE axis, so the direction
        # names the side directly - with a hair of buffer so the barrier never lands on the spot
        bounds = sorted([spot * Solve.STRIKE_BRACKET[0], spot * 0.9999]) \
            if leg.deal['Barrier_Type'].startswith('Down') \
            else sorted([spot * 1.0001, spot * Solve.STRIKE_BRACKET[1]])
    ends = [bounds] if bounds is None or seed is None else [
        [max(bounds[0], seed * (1.0 - Solve.SEED_BRACKET)),
         min(bounds[1], seed * (1.0 + Solve.SEED_BRACKET))], bounds]
    for attempt, span in enumerate(ends):
        try:
            solved, _, _, out = solve_deal_field(
                iterate, deal_path, field, target=target, bounds=span, reading=book.context)
            break
        except ValueError as error:
            if span is None or 'different signs' not in str(error):
                raise
            if attempt + 1 < len(ends):
                continue
            # brentq's sign check speaks in f(a) and f(b); a desk needs the economics said out loud
            raise ValueError(
                '{}: no {} in [{:.6g}, {:.6g}] lets this leg reach {:.6g} - the structure cannot '
                'be financed at these parameters'.format(
                    leg.deal['Reference'], field, span[0], span[1], target))
    leg.deal[field] = solved
    return solved, own_value(out, leg.deal['Reference'])


def compose(reference, legs, margin=None):
    """The priced legs as ONE bookable deal: a `StructuredDeal` whose `Children` are the legs with
    their solved values in place, exactly as they were priced. Settled in the legs' own settlement
    currency, so the container nets what the parts report without a cross of its own.

    The children sit INSIDE the deal here, because a quote is filed, hashed and read back whole.
    The deal TREE holds a container's children one level out - see `book_node`.

    A `margin` is RECORDED on the container (`margined`). The charge is already inside the solved
    coordinate, so this changes no value; a quote with no margin composes the block it always did.
    """
    return margined({'Object': 'StructuredDeal', 'Reference': reference,
                     'Currency': legs[0].deal['Currency'], 'Net_Cashflows': 'Yes',
                     'Children': [{'Instrument': {'.Deal': dict(leg.deal)}} for leg in legs]},
                    margin)


def margined(deal, margin):
    """`deal` recording the sales `margin` charged on it as `Sales_Margin` in
    `Sales_Margin_Currency`, in the currency it was declared in rather than the one it was
    converted to - what was agreed is what the ticket says; no margin leaves it as it was."""
    if margin:
        deal.update(Sales_Margin=margin['amount'], Sales_Margin_Currency=margin['currency'])
    return deal


def book_node(deal):
    """A composed deal as the NODE a job document's deal tree holds, its `Children` lifted off the
    deal block onto the node beside `Instrument` as `schema.splice_deal` lifts a booked one's."""
    node = {'Instrument': {'.Deal': {k: v for k, v in deal.items() if k != 'Children'}}}
    if 'Children' in deal:
        node['Children'] = copy.deepcopy(deal['Children'])
    return node


def mirror(deal):
    """The desk's side of a quoted deal: every leg's `Buy_Sell` flipped, nothing else touched.

    A quote is CLIENT paper while a trading book holds the BANK's position, so this is the one seam
    where paper becomes position. Both consumers read it - the approval that books the trade and
    the risk-impact step that prices the book plus the candidate - so a sign cannot disagree
    between them. A recorded sales margin rides along unchanged: the client's paper is worth minus
    the margin and the bank's side plus it, which is the flip doing its work, not a second entry.
    """
    flipped = copy.deepcopy(deal)
    blocks = [flipped] + [child['Instrument']['.Deal'] for child in flipped.get('Children', [])]
    for block in blocks:
        if 'Buy_Sell' in block:
            block['Buy_Sell'] = 'Sell' if block['Buy_Sell'] == 'Buy' else 'Buy'
    return flipped


def netting_set_references(document):
    """Every `NettingCollateralSet` Reference the book carries, sorted - the set names a quote may
    be booked under. A set nested inside another container is still a set, so the whole tree is
    walked rather than the top level."""
    return sorted(node['Instrument']['.Deal'].get('Reference')
                  for _, node in schema.netting_sets(document))


def check_netting_set(document, reference):
    """Refuse `reference` unless the book carries a `NettingCollateralSet` by that name.

    A CLIENT IS A NETTING SET: the counterparty and the CSA live on the set, and a trade booked
    anywhere else is invisible to the CVA projection that netting set is the unit of. So the set is
    checked at QUOTE time - a quote given under a set that does not exist is a quote nobody can
    approve. The refusal is worded as the XVA verb's, since both ask the same question.
    """
    if reference is None:
        return
    found = netting_set_references(document)
    if reference not in found:
        raise ValueError('the book carries no NettingCollateralSet called {!r} - its sets are '
                         '{}'.format(reference, ', '.join(found) or 'none'))


def read_policy(document):
    """The desk's quoting mandate off `Calc['Quote Policy']`, completed by `Structure.POLICY`'s
    declarations, or `None` where the book declares none - which turns the risk-impact half off. A
    field that will not read refuses HERE rather than at the later verb that compares against it.
    """
    section = Structure.POLICY.name
    policy = document.get('Calc', {}).get(section)
    if policy is None:
        return None
    completed = schema.declared_defaults(Structure.POLICY, policy)
    read = {f.name: completed[f.name] for f in Structure.POLICY.fields}
    try:
        read['firm_seconds'] = float(read['firm_seconds'])
        if read['firm_seconds'] < 0.0:
            raise ValueError('negative')
    except (TypeError, ValueError):
        raise ValueError('{}: firm_seconds {!r} - a quote is firm for a NUMBER of seconds, and a '
                         'window that cannot be read is one no approval could be measured '
                         'against'.format(section, policy.get('firm_seconds'))) from None
    if read['scope'] != 'vol':
        raise ValueError('{}: scope {!r} - v1 measures the vol book and nothing else, so any '
                         'other scope would quote a residual it never looked at'.format(
                             section, read['scope']))
    if read['floor'] != 'mid':
        raise ValueError('{}: floor {!r} - the only floor v1 implements is the mid, which is the '
                         'ruling that a quote never goes through it automatically'.format(
                             section, read['floor']))
    return read


def risk_document(book, nodes, surface):
    """The book as a GREEKS run, with `nodes` added to its deal tree and the vol quotes connected.

    Three edits and no others: the calculation becomes a quote's own (`priced_job`) with
    `Greeks: 'First'` - one backward off the ROOT netting set, so a leaf's `.grad` is the whole
    portfolio's - the candidate's nodes are appended, and `Quote_Sensitivity` goes to Yes on the
    `FXVolPrices` block, which is what leaves the surface connected to the quotes it was built from.

    That switch is worth exactly zero in the forward pass, so turning it on cannot move a price.
    """
    run = copy.deepcopy(book.document)
    run['Calc']['Calculation'] = priced_job(run['Calc']['Calculation'], Greeks='First')
    schema.job_children(run).extend(nodes)
    block = book.market()['Market Prices'][prices_block(surface)]
    run['Calc']['MergeMarketData']['ExplicitMarketData'].setdefault('Market Prices', {})[
        prices_block(surface)] = dict(block, instrument=dict(block['instrument'],
                                                             Quote_Sensitivity='Yes'))
    return run


def vol_risk(book, nodes, surface):
    """`{descriptor: dV/dq}` for the book plus `nodes` - the vol book in QUOTE coordinates.

    The attachment is harvested at BOOTSTRAP rather than at run, so this bootstraps its own copy
    and prices it in the SAME `Context`: the leaves `Config.quote_leaves` publishes are the tensors
    `Calculation.factor_leaf` was offered, and one backward off the root leaves `.grad` on them.

    Descriptors are SUMMED across every published block - one JSON number can feed two chains, and
    each family's partial is correct while neither is the answer.

    A tree pricing no trade has a value no quote moves, and no risk (`pricing.greeks`); a run that
    skipped a deal refuses by name (`utils.run_whole`), the risk of part of a book not being the
    book's.
    """
    from .config import CustomJsonEncoder
    run = risk_document(book, nodes, surface)
    context = book.context().load_json((json.dumps(run, cls=CustomJsonEncoder), 'risk'))
    context.bootstrap()
    utils.run_whole(context.run_job)
    risk = {}
    for descriptors, leaves in context.current_cfg.quote_leaves.values():
        if leaves.grad is None:
            continue
        for descriptor, value in zip(descriptors, leaves.grad.detach().cpu().numpy().ravel()):
            risk[descriptor] = risk.get(descriptor, 0.0) + float(value)
    return risk


def book_risk(book, surface, cache):
    """The book's OWN vol risk, kept in `cache` - an LRU the caller owns - under a hash of
    everything the run reads, each file by the name the book gives it; `None` caches nothing. The
    book alone is the half of the measurement that does not depend on what is quoted, so a
    standing book pays one greeks run per quote."""
    if cache is None:
        return vol_risk(book, [], surface)
    from . import content_hash
    calc = book.document['Calc']
    etag = content_hash({'deals': calc['Deals']['Deals'], 'market': calc['MergeMarketData'],
                         'calendar': calc.get('CalendDataFile'),
                         'calculation': calc['Calculation'], 'surface': surface})
    found = cache.get(etag)
    return found if found is not None else cache.put(etag, vol_risk(book, [], surface))


def risk_buckets(before, after, halves):
    """Per-bucket rows and the RESIDUAL HEDGE COST they add up to, in the report currency.

    A bucket's cost is the move in ABSOLUTE risk times that bucket's own half-spread: what it would
    cost, at the market's own two-way, to put the residual back flat. `dV/dq` is already a vega in
    report currency per unit of quote, so the product is money and nothing converts it. A NEGATIVE
    total is the trade shedding risk, and the policy decides how much of that saving is passed on.

    Only buckets the book quotes a two-way for are priced: a bucket with no quoted spread has no
    market price for its risk.
    """
    rows, cost = [], 0.0
    for bucket in sorted(halves):
        was, now, half = before.get(bucket, 0.0), after.get(bucket, 0.0), halves[bucket]
        delta = abs(now) - abs(was)
        rows.append({'bucket': bucket, 'before': was, 'after': now,
                     'delta': delta, 'half_spread': half})
        cost += delta * half
    return rows, cost


def risk_scale(rows, cost, policy, charge_full, min_ticket):
    """The policy applied: `(scale, saving, charge_effective, note)`.

    `scale` multiplies every leg's half-spread on the re-quote and lives in [0, 1]. Three rulings
    are in this arithmetic:

      - a risk-ADDING trade stays at the full two-way. The market spread is the CEILING - there is
        no surcharge past it - so a positive residual cost is simply no saving.
      - the mid is the FLOOR. The effective charge never goes below zero.
      - the min ticket is the ops floor UNDER the tightening, not a second ceiling over it: a
        min_ticket above the full spread leaves the scale at 1 rather than lifting the quote.

    A bucket standing past `bucket_limit` after the trade suspends the tightening entirely and is
    NAMED, however good the saving elsewhere looks.
    """
    limit = policy['bucket_limit']
    capped = next((row['bucket'] for row in rows
                   if limit is not None and abs(row['after']) > float(limit)), None)
    saving = 0.0 if capped is not None else max(0.0, -cost)
    effective = max(0.0, charge_full - float(policy['participation']) * saving)
    effective = max(effective, min_ticket)
    scale = 1.0 if charge_full <= 0.0 else min(1.0, effective / charge_full)
    note = None if capped is None else (
        '{} stands at {:.6g} after the trade, past bucket_limit {:g} - no tightening '
        'applies'.format(capped, next(row['after'] for row in rows if row['bucket'] == capped),
                         float(limit)))
    return scale, saving, scale * charge_full, note


def run_recipe(book, structure, params, reference, spot, charge=0.0, seed=None, forward=None):
    """One whole pass of the recipe at MID, from fresh legs.

    Materializes the legs and runs the steps in order against the book as it stands. EVERY leg
    prices at the mid surface: what the market charges for the two-way is levied as a charge on the
    solved coordinate rather than by pricing the legs on two different books at once, so what the
    finished legs are worth IS what the trade marks at once booked.

    `charge` is what the desk levies in the pricing currency - the sales margin and the two-way's
    own charge together - and it moves the SOLVED coordinate: on the client's paper the structure
    is worth minus what the desk charges for it.

    `seed` is an earlier pass's `solved`, and each solve brackets narrowly around its own root in
    it; the charge moves a coordinate by a spread's width, so the second pass need not search the
    whole bracket again.

    Returns `(legs, premiums, solved, params)`, `params` the ticket priced - a solved parameter
    written in. Legs are FRESH because `run_solve` writes the solved value back onto the leg it
    moved, so a second pass over the first pass's legs would seed itself from the answer it is
    meant to find. `forward` answers the pair's forward to the delivery, for a parameter solve.
    """
    legs = materialize(structure, params, book, reference)
    by_role = {leg.role: leg for leg in legs}

    premiums, solved = {}, {}
    for step in structure.recipe:
        if isinstance(step, SolveUnknown):
            legs, premiums, solved, params = run_unknown(
                book, structure, params, reference, step, legs[0].to_market(spot), charge, seed,
                forward)
            continue
        if step.role not in by_role:
            raise ValueError('{}: the recipe names leg {!r}, which is not declared'.format(
                structure.__name__, step.role))
        leg = by_role[step.role]
        if isinstance(step, Price):
            premiums[leg.role] = run_price(book, leg.deal)
        elif isinstance(step, Solve):
            # the target is the legs already priced, and the desk's charge with them: the client's
            # paper is worth minus what they are charged for it
            target = step.target.value(premiums) if isinstance(step.target, Premium) \
                else float(step.target)
            value, premiums[leg.role] = run_solve(
                book, leg, step.field, target - charge, spot,
                (seed or {}).get(leg.role, {}).get(step.field))
            solved.setdefault(leg.role, {})[step.field] = value
        else:
            raise ValueError('{}: {!r} is not a recipe step'.format(structure.__name__, step))

    unpriced = [leg.role for leg in legs if leg.role not in premiums]
    if unpriced:
        raise ValueError('{}: the recipe never prices {}'.format(
            structure.__name__, ', '.join(unpriced)))
    ordered_strikes(structure, params, legs, solved, forward)
    return legs, premiums, solved, params


def ordered_strikes(structure, params, legs, solved, forward):
    """Refuse a strike the recipe solved that lands across one the ticket states, on the pair, in
    a structure declaring the order its strikes keep (`Structure.order`): the solved strike, the
    stated one and the pair's forward (`forward`), in the structure's own words. A stated strike
    is the client's and is never judged against another."""
    if not structure.order:
        return
    variation = variation_for(structure, params)[1]
    declared = {leg.role: leg for leg in (variation.legs if variation else structure.legs)}
    senses = list(structure.order)
    struck = [(leg.role, senses.index(declared[leg.role].pinned['Option_Type']),
               leg.to_market(leg.deal['Strike_Price'])) for leg in legs]
    for role, rank, strike in struck:
        if 'Strike_Price' not in solved.get(role, {}):
            continue
        for other, held, level in struck:
            if other in solved or held == rank or (
                    strike < level if rank < held else strike > level):
                continue
            stated = declared[other].slots['Strike_Price']
            raise ValueError(
                "{}: the {} solves to {:.6g}, {} the {} of {:.6g} the ticket states, and a {} "
                "strikes its {}s below its {}s. The pair's forward is {:.6g}: state a {} {} "
                'it'.format(structure.__name__, structure.order[senses[rank]], strike,
                            'below' if rank > held else 'above', stated, level,
                            structure.vernacular.split(',')[0], *structure.order.values(),
                            forward(), stated, 'below' if held < rank else 'above'))


def run_unknown(book, structure, params, reference, step, spot, charge, seed, forward):
    """`step` over the ticket, `(legs, premiums, solved, params)` as `run_recipe` returns them.

    `structure.unknown` names the blank parameter and its bracket, `spot` being the pair in market
    terms; `brentq` moves it, every leg rebuilt from the ticket with the candidate written in and
    priced together, until the legs sum to the `step.target` parameter - crossed from
    `notional_currency` as a margin is - less `charge`. `seed` is an earlier pass's `solved` and
    narrows the bracket to `Solve.SEED_BRACKET` around its root, falling back to the full one. No
    root refuses with the economics said; no blank prices the legs as stated.
    """
    from scipy import optimize
    path, bracket = structure.unknown(params, spot)
    tried = {}

    def priced(value):
        if value not in tried:
            ticket = structure.completed(params, path, value, forward)
            legs = materialize(structure, ticket, book, reference)
            tried[value] = legs, run_prices(book, [leg.deal for leg in legs]), ticket
        return tried[value]

    root = None
    if path is not None:
        target = margin_value(book, {'amount': params[step.target],
                                     'currency': params['notional_currency']})['value']
        before = next((solved[path] for solved in (seed or {}).values() if path in solved), None)
        ends = [bracket] if before is None else [
            (max(bracket[0], before * (1.0 - Solve.SEED_BRACKET)),
             min(bracket[1], before * (1.0 + Solve.SEED_BRACKET))), bracket]
        for attempt, span in enumerate(ends):
            try:
                root = float(optimize.brentq(
                    lambda x: sum(priced(float(x))[1]) - (target - charge), *span))
                break
            except ValueError as error:
                if 'different signs' not in str(error):
                    raise
                if attempt + 1 < len(ends):
                    continue
                raise ValueError(
                    '{}: no {} in [{:.6g}, {:.6g}] lets the legs reach {:.6g} - the structure '
                    'cannot be financed at these parameters'.format(
                        reference, path, span[0], span[1], target - charge)) from None
    legs, values, ticket = priced(root)
    return (legs, {leg.role: value for leg, value in zip(legs, values)},
            {leg.role: {path: root} for leg in legs} if path else {}, ticket)


def risk_impact(book, params, reference, surface, legs, halves, charge_full, cache):
    """The whole risk-impact step over a candidate the two-way has already been charged on.

    Measures the book with the candidate's MIRROR on it and without - the book alone through
    `cache` - prices the difference at the market's own two-way, applies the policy, and hands back
    the `risk` block the outcome carries - `scale` included, which is what the quote's charge is
    multiplied by before the coordinate is re-solved.

    Five ways out, each leaving `scale` at None with the reason NAMED rather than reported as a
    scale of 1 nobody can distinguish from a decision: the book declares no `Quote Policy`; it
    quotes no two-way at all, so there is no spread to tighten and no half-spread to price a bucket
    at; NO LEG could be read, so there is no charge at all and `charge_full` stays null rather than
    reporting a zero nobody measured; the charge is not positive; or no vol quote leaves are
    published, so there are no coordinates to measure in.
    """
    policy = read_policy(book.document)
    empty = {'coordinates': 'quote-space', 'buckets': [], 'saving': None, 'charge_full': None,
             'charge_effective': None, 'scale': None, 'policy': policy}
    if policy is None:
        return dict(empty, note='the book declares no {} block - the risk step does not run, so '
                                'no charge is tightened'.format(Structure.POLICY.name))
    if not halves:
        return dict(empty, note='{} carries no two-way - there is no spread to tighten'.format(
            prices_block(surface)))
    if charge_full is None:
        return dict(empty, note='no leg of this structure shows an FX vol quote sensitivity - '
                                'the two-way reached none of them, so nothing was charged and '
                                'there is no charge to tighten')
    if charge_full <= 0.0:
        return dict(empty, charge_full=charge_full,
                    note='the two-way captured {:.6g} - there is nothing to give back'.format(
                        charge_full))

    # the MIRROR is the desk's side, and the same verb the approval books through, so the risk
    # measured and the trade booked cannot disagree by a sign
    candidate = book_node(mirror(compose(reference, legs)))
    before = book_risk(book, surface, cache)
    after = vol_risk(book, [candidate], surface)
    if not (before or after):
        return dict(empty, charge_full=charge_full,
                    note='the book bootstraps no FX vol surface from quotes, so the '
                         'residual has no quotes to be measured against and no '
                         'tightening applies')

    rows, cost = risk_buckets(before, after, halves)
    # a bp of NOTIONAL in the report currency: the notional is in its own currency and the charge
    # is in the run's, so the ops floor crosses on the same FxRate ratio `engine_spot` reads
    market = book.market()
    min_ticket = float(policy['min_ticket_bp']) * 1e-4 * float(params['notional']) * \
        engine_spot(market, str(params['notional_currency']).upper(),
                    reporting_currency(book.document))
    scale, saving, effective, note = risk_scale(rows, cost, policy, charge_full, min_ticket)
    return {'coordinates': 'quote-space', 'buckets': rows, 'saving': saving,
            'charge_full': charge_full, 'charge_effective': effective, 'scale': scale,
            'policy': policy, 'note': note}


class QuotedLeg(Answer):
    """One priced leg of a quote, on the client's side of it."""
    fields = [
        F('reference', 'Text', description="The leg's reference in the book"),
        F('role', 'Text',
          description='What the leg is for in the structure, as its recipe names it'),
        F('deal_type', 'Text', description='The type of trade the leg books'),
        F('buy_sell', 'Text', values=['Buy', 'Sell'],
          description="The client's side of the leg, the bank holding the other"),
        F('strike_market', 'Float',
          description='The strike in market terms, the pair as it is quoted, blank where the leg '
                      'has none'),
        F('barrier_market', 'Float',
          description='The barrier in market terms, the pair as it is quoted, blank where the leg '
                      'has none'),
        F('premium', 'Float',
          description="The leg's value at mid in the quote's currency, positive where the client "
                      'pays for it and negative where the client is paid'),
        F('solved', 'Container',
          description='Each field of the leg the recipe solved and its value as the engine states '
                      'it - a strike on a quote-currency notional being its inverse - blank where '
                      'none was'),
        F('note', 'Text',
          description='What the quoting decided about the leg, or why no spread reached it, blank '
                      'where nothing'),
        F('model', 'Text',
          description='Which spot model priced the leg, in words, blank where its type takes none'),
        F('spread_charge', 'Float',
          description="The two-way spread charged on the leg in the quote's currency, blank where "
                      'no vega could be read'),
        F('spread_source', 'Text',
          values=['surface', 'lognormal reading'],
          description="Where the vega the charge is read off came from: surface, the leg's own run "
                      "on the surface's quotes; lognormal reading, the same leg at the same terms "
                      'priced lognormal, a leg under a fitted spot model reading nothing off the '
                      'quotes and so showing no vega to them; blank where none was read'),
        F('spread', 'Table',
          description="Per volatility pillar, the client paper's vega, the market's half spread "
                      "and the charge it makes in the quote's currency, blank where none was read")]


class Quote(Answer):
    """A structure priced against the book (`quote`), every money in its `currency` and on the
    client's side, as a run files it under `stats.Quote` and a pending quote holds it."""
    fields = [
        F('quote_id', 'Text',
          description='The identifier the quote is filed and accepted under'),
        F('structure', 'Text', description='The structure quoted'),
        F('params', 'Container',
          description="The client's ticket completed with the structure's defaults, a solved "
                      'ticket parameter written in while a solved strike or barrier stays on its '
                      'leg'),
        F('defaulted', 'Table',
          description='Each parameter the client did not state, which the quote took at the '
                      "structure's declared default and params holds at it, blank where the ticket "
                      'stated every one'),
        F('variation', 'Text',
          description='Which way the structure is dealt, blank where it is dealt one way'),
        F('client', 'Container',
          description='The currencies the client buys and sells, blank where the structure is '
                      'dealt one way'),
        F('netting_set', 'Text',
          description="The client's netting set the trade books into, blank where it books at the "
                      "book's root"),
        F('legs', 'Table', parts=QuotedLeg, description='One entry per leg'),
        F('net_mid', 'Float',
          description="The legs' premiums summed, the client's paper at mid, which is what the "
                      'trade marks at once booked'),
        F('net', 'Float',
          description='The mid plus the edge, with the sales margin where the charge is carried '
                      'on the premium, in the client\'s sign: on a premium-charged structure what '
                      'the client pays, and on a solved one a figure no cash equals, its negative '
                      'being the sales margin the bank gains'),
        F('charged_on', 'Text',
          description="The term that carries the desk's charge - a strike, a barrier, a width or "
                      'a tier - or premium where nothing was solved'),
        F('premium', 'Container',
          description='What the client pays for the structure, which an acceptance books the '
                      "bank's side at minus, per unit",
          parts=[
              F('amount', 'Float',
                description='The money the client pays, positive where the client pays and '
                            'negative where it is paid: the premium the ticket states where a '
                            'term was solved to it, nought where a leg was solved to fund the '
                            'rest, else the net'),
              F('currency', 'Text',
                description="The currency the premium is paid in, the ticket's notional currency "
                            "where the ticket states the premium, else the quote's")]),
        F('spot', 'Container',
          description='The spot the legs were struck on, in market terms, where it came from - '
                      'the book or the terminal - and why where it fell back'),
        F('forward', 'Float',
          description="The pair's outright to the delivery date, in market terms"),
        F('edge', 'Float',
          description="The two-way spread levied, the desk's capture in the quote's currency, the "
                      'sum of the legs\' spread charges and never the sales margin'),
        F('currency', 'Text',
          description="The book's reporting currency, which every money of the quote is in"),
        F('spread_note', 'Text',
          description='Why there is no two-way to charge and the quote is at mid, blank where '
                      'there is one'),
        F('notes', 'Table',
          description='What the quoting did that the book did not say, and each leg priced under '
                      "a fitted spot model, which shows no vega to the surface's quotes, blank "
                      'where nothing'),
        F('risk', 'Container',
          description="What the trade does to the book's risk to each quoted pillar and the "
                      'charge the desk policy scales from it'),
        F('valuation_configuration', 'Container',
          description='The spot models the quote priced on that an acceptance adds to the book, '
                      'blank where none'),
        F('deal', 'Container', default=None,
          description="The structure as the client's paper, on the quote as first given alone"),
        F('margin', 'Container', default=None,
          description='The sales margin as agreed, its currency and its value in the quote\'s '
                      'currency, where one was posted'),
        F('files', 'Container', default=None,
          description='Where the service filed the quote and its sheet on its own disk, on the '
                      'quote as first given'),
        F('pinned', 'Container', default=None,
          description='The book plan and market values the quote was struck on and the age of its '
                      'oldest board row, on a desk keeping a record, on the quote as first given')]


def quote(document, structure_name, params, spot_source=None, netting_set=None, margin=None,
          cache=None, reading=None):
    """Price a structure against a book, and hand back the quote plus the deal it would book.

    `document` is a wire-form job document - the book - and travels whole, never a patch. `params`
    are the client's numbers, in the market's own terms, and come back COMPLETED by the structure's
    own declared defaults, a solved ticket parameter written in, and each default filled in named
    under `defaulted`. The answer carries `quote_id`,
    `structure`, `params`, the `variation` selected and the `client` cashflows read off it, `netting_set`, a row per leg (reference, role,
    deal type, side, market-terms strike and barrier, premium, whatever was solved, the two-way
    `spread_charge` levied on it with its `spread_source` and pillar rows, any `note` and the
    `model` that priced it, `priced_by`), `net`,
    `net_mid`, `edge`, `currency` - the one every other money here is in, the book's reporting
    currency (`reporting_currency`) - `charged_on`, `premium` - `{amount, currency}`, what the
    client pays for the structure in the currency it is paid in, which an acceptance books the
    mirror at - `spot`, `risk`, `notes` - what the runner did that the
    book did not say, a book stating too few inner paths for a simulated leg among them -
    `valuation_configuration`, and `deal` - the composed `StructuredDeal` in wire form, ready for
    the booking verb. `quote_id` hashes the structure, the
    parameters, the market the book was carrying AND a submission clock: a quote is an ACT, so two
    identical asks minutes apart are two quotes.

    THE TWO-SIDED HALF IS A CHARGE. Every leg prices at the MID, and where the book's `FXVolPrices`
    block carries a two-way each leg's VEGA is read at the mid solution in the quote coordinates
    those sides are quoted in - one first-order greeks run per leg, on the client's paper - and
    charged `sum over pillars of |vega| x half`. The side a pillar is dealt on therefore follows the
    RISK rather than the leg's `Buy_Sell` label, which is why a geared strip short vol at every ATM
    pillar pays the spread instead of being paid it. A leg priced under a pinned spot model reads
    nothing off the written surface, so its vega comes from the LOGNORMAL reading of the same leg at
    the same terms and `spread_source` says so. Each leg pays its own spread; the legs of one
    package are not netted against each other. The charge moves the coordinate the recipe SOLVES,
    so `net_mid` - the finished legs at mid - is what the trade marks at once booked and `net` is
    that plus the charge. `edge` IS the charge, non-negative by construction. A leg no reading
    reaches carries `spread_charge` null with a note, never a zero, and so does the structure's own
    `risk.charge_full` where no leg could be read; `spread_note` names a book that quotes no
    two-way at all. A pillar's `half` is always the MARKET's half-spread, the same number
    `risk.buckets` prices a residual at - a policy's tightening is stated once under `risk.scale`
    and carried in the money, never in the quote it is a fraction of.

    `spot` names the market this quote was struck on: `value_market` is the pair as the client
    quotes it, READ off the document the legs priced against rather than taken from the caller,
    beside the caller's `source` ('terminal' or 'book') and its `note`. `forward` is the pair's
    outright to the ticket's delivery on that same axis (`forward_rate`).

    THE SALES MARGIN. `margin` is `{'amount': 50000.0, 'currency': 'ZAR'}`, what the desk charges,
    stated as money in whatever currency it was agreed in. It crosses to the pricing currency at
    this document's own spots (`margin_value`) and is charged the way the two-way is, on the ONE
    coordinate the quote has: the financing leg raises the premiums it finances plus the charge, a
    single-solve strip targets minus the charge rather than zero, a solved ticket parameter makes
    the legs worth the stated premium less it, and a ticket that SOLVES NOTHING
    charges the PREMIUM instead - the client simply pays more, the booked legs stay at mid, and
    `charged_on` names which it was. So on a solving structure `net` reads the margin back NEGATIVE
    - the client holds paper worth minus what they paid for it - and the booked `mirror` marks the
    bank's side at plus the margin and the edge together; on a premium-charged one the client's
    payment moves against them by both and the mirror marks at mid. A recipe that solves MORE than
    one coordinate refuses by name: every strike of it is the client's own. The composed deal
    records the amount as declared. Absent, the answer carries no `margin` at all and every number
    is what it was.

    THE RISK-IMPACT HALF, off unless the book declares a `Calc['Quote Policy']` block. Where it
    does, the mid candidate is MIRRORED into the desk's side and the book's vol risk is measured
    with it and without it in quote coordinates. Each bucket's move in ABSOLUTE risk times that
    bucket's own half-spread is what hedging the residual costs; a negative total is a SAVING, and
    `participation` of it comes off the charge, `charge_effective = scale x charge_full`. `cache`
    holds the book-alone half across quotes - `book_risk`'s - and `None` measures it every time.

    ONE PASS, NOT A FIXED POINT - a stated approximation. Both the vegas and the risk buckets are
    the MID solution's while the charge moves the solved coordinate, so the quoted structure's vega
    and residual are not exactly the ones priced; the move is second order and the reported buckets
    are the mid candidate's. A risk-ADDING trade quotes at the full spread, so `scale` stays in
    [0, 1].

    `valuation_configuration` is what THIS quote's passes pinned, never what the book already
    declared; the pin lives on the quote's copy and dies with it, so `/book/quote` merges it into
    the book as part of the booking act. `netting_set` names an existing `NettingCollateralSet` -
    the CLIENT, that being where the counterparty and the CSA are declared - and the approval books
    the mirror UNDER that node, inside the subtree the CVA projection prices. It is checked against
    THIS document before anything is priced; `None` is the root booking.

    `reading` makes the context each pricing loads on, `Context.reading` of one that loaded the
    book; by default the quote's first load is that one, so the calendar is parsed once a quote.
    """
    from . import Context, content_hash
    from .config import CustomJsonEncoder
    # authored objects and a file's wire form become one shape here, so every copy below is plain
    # JSON and a solve's own re-serialisation cannot trip over a Timestamp
    document = json.loads(json.dumps(document, cls=CustomJsonEncoder))
    # the client is checked before the price: a quote nobody could approve is not worth the solves
    check_netting_set(document, netting_set)
    structure = structure_named(structure_name)
    first = (reading or Context)()
    market = market_of(document, context=first)
    book = Loads(document, reading or first.reading)
    # what the BOOK already pinned, so what is reported below is what THIS quote pinned
    already = market['Valuation Configuration']
    margin = margin_value(book, margin)
    solves = [step for step in structure.recipe if isinstance(step, (Solve, SolveUnknown))]
    if margin is not None and len(solves) > 1:
        raise ValueError(
            'a margin is charged by moving the ONE coordinate a recipe solves, and {} solves {} of '
            'them - every strike of it is the client\'s own. Quote it at strikes the margin is '
            'already in'.format(structure_name, len(solves)))
    # a declared default is part of what was quoted, so it is filled in before the id is hashed and
    # before the outcome reports the parameters, rather than inside `materialize` alone
    ticket, params = params, declared(structure, params)
    variation, dealt = variation_for(structure, params)
    side = dict(zip(Variation.BUYS.values, split_pair(params['pair'])))
    quote_id = content_hash({
        'structure': structure_name, 'params': params, 'netting_set': netting_set,
        'margin': margin, 'market': market, 'at': time.perf_counter()})
    reference = '{}-{}'.format(structure_name, quote_id[:8])

    probe = materialize(structure, params, book)[0]
    spot = engine_spot(market, probe.deal['Underlying_Currency'], probe.deal['Currency'])
    surface = probe.deal['FX_Volatility']
    halves = quote_two_way(market, surface)
    # the coordinate THIS ticket solves: a parameter solve has one only where the ticket leaves a
    # blank, and the forward it may be placed about is priced once, for the solve and the outcome
    moved = [field for field in (step.field if isinstance(step, Solve) else structure.unknown(
        params, probe.to_market(spot))[0] for step in solves) if field]
    forward = functools.lru_cache(maxsize=None)(lambda: forward_rate(book, params))

    # the desk's own charge rides the coordinate the recipe SOLVES, or the premium where it solves
    # nothing; either way the client pays the margin and the two-way on top of the mid
    charge = margin['value'] if margin else 0.0
    legs, premiums, solved, priced_params = run_recipe(
        book, structure, params, reference, spot, charge if moved else 0.0, forward=forward)
    # the MID solution's own vegas, one greeks run per leg, and never made at all on a book that
    # quotes no two-way: there is nothing to charge them at
    vegas = [leg_vega(book, leg, surface) for leg in legs] if halves \
        else [(None, None, leg.note) for leg in legs]
    blocks = [spread_block(vega, source, halves) for vega, source, _ in vegas]
    priced = [block['spread_charge'] for block in blocks
              if block['spread_charge'] is not None]
    # a charge NO leg could be read for is not a charge of nothing; it is a charge nobody measured
    full = sum(priced) if priced else None
    risk = risk_impact(book, params, reference, surface, legs, halves, full, cache)
    # what the charge was levied AT: the base pass takes the full two-way, a tightened quote the
    # policy's own scale, and the rows below are rebuilt at the money that was really charged
    charged = 1.0 if risk['scale'] is None else risk['scale']
    levied = charged * (full or 0.0)
    if levied and moved:
        legs, premiums, solved, priced_params = run_recipe(
            book, structure, params, reference, spot, charge + levied, solved, forward)
    if charged != 1.0:
        blocks = [spread_block(vega, source, halves, charged) for vega, source, _ in vegas]
    net = sum(premiums.values()) + levied + (0.0 if moved else charge)
    # what the client pays: the premium a ticket states where the recipe solved a parameter to it,
    # nothing where a leg was solved to fund the rest, and the net where nothing was solved
    target = next((step.target for step in solves if isinstance(step, SolveUnknown)), None)
    paid = ({'amount': float(params[target]), 'currency': str(params['notional_currency']).upper()}
            if moved and target else {'amount': 0.0 if moved else net,
                                      'currency': reporting_currency(document)})
    # the market the legs priced on, the pins the passes wrote on the quote's copy in it
    pinned = book.market()

    outcome = {
        'quote_id': quote_id, 'structure': structure_name, 'params': dict(priced_params),
        # a term the client never stated reads as the structure's default wherever it is shown
        'defaulted': [key for key in params if key not in ticket] or None,
        # WHICH WAY it was dealt, and the client's own two cashflows read off the variation that
        # was priced rather than off the ticket, so the booking and the account of it agree. Both
        # null for a structure declaring one form
        'variation': variation,
        'client': {'buys': side[dealt.buys],
                   'sells': side[schema.flipped(Variation.BUYS, dealt.buys)]}
        if dealt else None,
        # WHO the quote is for, always said: a null is the root booking, never an unanswered
        # question
        'netting_set': netting_set,
        'legs': [dict({'reference': leg.deal['Reference'], 'role': leg.role,
                       'deal_type': leg.deal['Object'], 'buy_sell': leg.deal.get('Buy_Sell'),
                       'strike_market': leg.to_market(leg.deal['Strike_Price'])
                       if 'Strike_Price' in leg.deal else None,
                       'barrier_market': leg.to_market(leg.deal['Barrier_Price'])
                       if 'Barrier_Price' in leg.deal else None,
                       'premium': premiums[leg.role], 'solved': solved.get(leg.role),
                       # what the runner decided about this leg that the parameters did not say
                       'note': note, 'model': priced_by(pinned, leg.deal)}, **block)
                 for leg, (_, _, note), block in zip(legs, vegas, blocks)],
        # the finished legs are AT MID, so what they are worth is what the trade marks at, and what
        # the client is quoted is that plus everything the desk charged on the coordinate below
        'net': net,
        'net_mid': sum(premiums.values()),
        # WHICH coordinate carried the desk's charge - the field the recipe solved, or the premium
        # where it solves nothing and the client simply pays more
        'charged_on': moved[0] if moved else 'premium',
        'premium': paid,
        # the spot the legs were ACTUALLY struck on, read back off the document rather than taken
        # from the caller; the caller owns only the account of where it came from
        'spot': dict({'source': 'book', 'note': None}, **(spot_source or {}),
                     value_market=legs[0].to_market(spot)),
        # the pair's outright to the ticket's delivery, in the market terms the spot is quoted in
        'forward': forward(),
        # every number above is CLIENT-frame; the desk's capture is said once under its own name,
        # and it IS the charge, so it is non-negative by construction
        'edge': levied,
        # the one currency every money in this outcome is in, legs, spread and risk rows included,
        # but the premium, which names its own
        'currency': reporting_currency(document),
        'spread_note': None if halves else '{} {} - there is no two-way to charge, so the quote '
        'is the mid'.format(prices_block(surface),
                            'carries no Quoted Bid or Quoted Ask'
                            if quote_points(market, surface) else 'is not on this book'),
        # what the RUNNER did to this job that the book did not say - the quote prices a simulated
        # leg on the declared count whatever the book states, and a thinner book is told so here -
        # and each leg under a fitted law, which shows the surface no vega
        'notes': [x for x in [thin_paths(document['Calc']['Calculation'])] + [
            UNSURFACED.format(leg.role) for leg, (_, source, _) in zip(legs, vegas)
            if source == 'lognormal reading'] if x] or None,
        # what the residual this trade leaves on the book costs to hedge, and what the policy did
        # with it. `scale` is None where the feature never ran; the note says why
        'risk': risk,
        # the MODEL these legs were priced under where it is not the book's own default - the pin
        # `spot_model` wrote on the quote's copy, which `/book/quote` merges into the book
        'valuation_configuration': {
            deal_type: entry for deal_type, entry in pinned['Valuation Configuration'].items()
            if entry != already.get(deal_type)} or None,
        'deal': compose(reference, legs, margin)}
    if margin:
        # the charge as declared and as converted. `net` above reads it back NEGATIVE, that being
        # the client's paper; the booked mirror marks the bank's side at plus it
        outcome['margin'] = margin
    return outcome
