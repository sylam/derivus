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

"""Field declarations, the emitters that read them off the classes, and `mapping`.

A deal's schema composes named field GROUPS rather than the class hierarchy (`FXAdmin` is shared by
eight deals with no common base, `Admin` by all 47), so a group is a module-level constant a class
lists. A price factor's block is one flat dict, so a factor class declares a flat list. `System` and
the create-deal menu are the only hand-written stores.

Authoring-time metadata for the UI, the docs generator and the Excel add-in - a type's entry IS its
descriptors, keyed by the JSON key an author writes. `default=` is the exception the engine reads:
`declared_defaults` completes a calculation's params from it and `DealFields` answers a deal's read
by name, for `convention=True` fields only. `bind=` says which fields a job may change without
recompiling - see `partition_factor`.

`mapping` is assembled at the bottom, because the declaring modules import `F` from here.
"""

import copy
import logging
import numbers
import re
from collections import namedtuple

import numpy as np
import pandas as pd

from . import utils


#: `default=REQUIRED` - the author must supply it. Every top-level field declares it or a default,
#: a null one being a convention's; only a table's columns and a container's children declare none.
REQUIRED = object()

#: The blank FORM of a shape-valued field: one degenerate knot, a curve having no empty value.
BLANK = {
    'Curve': '[{"label":"None", "data":[[0.0,0.0]]}]',
    'Surface': '[[0.0,1.0], [1.0,0.0]]',
    'Space': '{"0.0":[[0.0,0.0],[0.0,0.0]]}',
}

#: The types whose content is a coordinate grid plus ONE value column - `[[tenor, rate], ...]`,
#: `[[moneyness, expiry, vol], ...]`. Only the last column is content, so `bind` splits the field.
SHAPED = tuple(BLANK)

#: The day-count menu every rate field declares - the conventions the engine accrues, spelled
#: once there.
DAY_COUNTS = tuple(utils.DayCount.CODES)

#: The convention every `Quasi_Seed` field declares: the scramble seed of a quasi-random draw.
QUASI_SEED = 1234

#: The one key of a `Bootstrapper Configuration` entry that is not a hyperparameter: the STEM of
#: the `Market Prices` type the entry routes on, the type being that value plus `Prices`.
PRICES_KEY = 'Prices'

#: The VALUE keys of a `Market Prices` quote row, for every family at once. Read by both
#: `update_market_quote`'s tick guard and `partition_market_price`'s projection.
MARKET_QUOTE_VALUES = ('Quoted_Market_Value', 'Quoted_Bid', 'Quoted_Ask', 'Timestamp')

#: Which of those a row cannot be without: a mid is MOVED and never removed, so a patch clearing it
#: refuses. Sides and stamp are absent whenever the source has no print for them.
MARKET_QUOTE_REQUIRED = ('Quoted_Market_Value',)

#: How `mapping` renders each type for Handsontable. Rendering only, derived on the way out.
WIDGET_FORMAT = {
    'Date': {'type': 'date', 'dateFormat': 'YYYY-MM-DD'},
    'Float': {'type': 'numeric', 'numericFormat': {'pattern': '0,0.00'}},
    'Basis': {'type': 'numeric', 'numericFormat': {'pattern': '0,0.00'}},
    'Percent': {'type': 'numeric', 'numericFormat': {'pattern': '0.00 %'}},
    'Integer': {'type': 'numeric', 'numericFormat': {'pattern': '0.'}},
    'Text': {}, 'Period': {}, 'Table': {},
}

#: The `obj` token `mapping` uses per type, for a table declaring its columns positionally.
OBJ_TOKEN = {'Date': 'DatePicker', 'Float': 'Float', 'Integer': 'Integer', 'Text': 'Text',
              'Percent': 'Percent', 'Basis': 'Basis', 'Period': 'Period', 'Table': 'ResetArray'}

#: A blank table by its type: a plain `Table`, or the `utils` container it is carried as. `'null'`
#: is what a widget writes for an empty table, so it is the declared blank of every table on a deal.
BLANK_TABLE = {'DateList': lambda: utils.DateList({}),
               'DateEqualList': lambda: utils.DateEqualList([]),
               'CreditSupportList': lambda: utils.CreditSupportList([]),
               'DateValueList': list, 'Table': list}

#: The types whose wire form is the `utils` token of the same name, a scalar's or a whole table's,
#: which `mapping` publishes as the field's `obj`: the token a front end writes, a widget cannot say.
TOKENS = ('Period', 'Percent', 'Basis') + tuple(name for name in BLANK_TABLE if name != 'Table')

#: What one declared field's value must BE once `decode_wire` has run, and the wire form to name
#: where it is not, keyed by its `type`. A declaration absent here is one nothing checkable can be
#: said about from the descriptor alone - a Text, a table, a shape, and a Period, which is a
#: `DateOffset` on a deal and the bare string a desk posts a convention as - save a Text naming a
#: price factor, which is a name (`value_message`). A scaled number is a number: the tag says
#: which unit it was authored in.
AUTHORED = {'Date': ((pd.Timestamp,), '{".Timestamp": "2027-01-15"}'),
            'Float': ((numbers.Real, utils.Scaled), 'a number'),
            'Integer': ((numbers.Real, utils.Scaled), 'a number')}


#: One payment a date settles - the `pricing.cash_settle` call its pricer makes: the field naming the
#: `currency` (a blank one is the deal's own `Currency`), the field stating the `amount` where the
#: terms fix it - none where the payoff decides it - and its `sign`, 1 received and -1 paid.
#: `otherwise` is the date field it settles on where this one is blank.
Cash = namedtuple('Cash', 'currency amount sign otherwise', defaults=(None, 1.0, None))

#: What a deal type OBSERVES: `index` the field naming a fixing's factor, or a pair, first over
#: second, `family` its type, `table` and `column` the cell a print fills, `elects`/`expires` the
#: choice and day an expiry vests, `monitors` barrier days, `unless` the (field, value) naming none.
Observes = namedtuple('Observes', 'index family table column elects expires monitors unless',
                      defaults=(None,) * 6)

#: What a deal type's SA-CCR exposure is read off: `amount` its size, a notional in the currency
#: `currency` names or units priced at the factor `price` names (`underlying`'s where None), units
#: too where a type naming a currency states them under the (field, value) `units` (`priced`), a
#: table's per period as its compile binds it, None where its amounts are fixed today;
#: `underlying` its primary risk factor (an FX trade's other currency), `start` its start, `long`
#: the (field, value) long that factor or, an option, bought, else by the amount's sign; `strike`,
#: `expiry` and `call` the (field, value) of a call where an option, True always one; `amortisation`
#: its steps; `other` an FX trade's amount in that other currency, where its terms state one; `runs`
#: the (field, value) under which it runs to its end, else settling at its start; `average` the
#: field stating what has fixed of the average an option is on; `digital` the (field, value) of a
#: digital paying its amount in cash, in the currency its settlement states, any value after it one
#: paying it in units of its underlying, True always the first (`pays`); `end` its last day, the
#: last its tenor fields name where None; `per` the table a strip deals its amount again at every
#: row of, each row's first cell the day it fixes, an option's expiry. A type of several declares
#: each.
class Exposure(namedtuple('Exposure', 'amount currency underlying price start long strike expiry call '
                                      'amortisation other runs average digital end per units', defaults=(None,) * 16)):
    __slots__ = ()

    def priced(self, fields):
        """Whether a deal stating `fields` states the amount this declares in units, priced at a
        unit's price (52.36), not as a notional in the currency `currency` names."""
        return not self.currency or bool(self.units) and fields[self.units[0]] == self.units[1]

    def pays(self, fields):
        """How a deal stating `fields` pays the amount this declares: 'cash' a digital paying it,
        'units' one paying it in units of its underlying, None no digital."""
        digital = self.digital
        if digital is True or digital and fields[digital[0]] == digital[1]:
            return 'cash'
        return 'units' if digital and fields[digital[0]] in digital[2:] else None

    def against(self, fields, amount):
        """What a deal stating `fields` deals in the currency `underlying` names against `amount` of
        the one `currency` names (CRE52.35): its `other` field's magnitude, else `amount` at its
        strike; None where this declares neither or names no underlying."""
        if self.other:
            return abs(fields[self.other])
        return amount * fields[self.strike] if self.strike and self.underlying else None

#: Amounts fixed today (`Exposure`): no risk factor CRE52 charges, their value in V alone.
KNOWN_CASH = Exposure(None)


class Row(object):
    """The ordered fields of one table row - each column a full `F`."""
    __slots__ = ('fields',)

    def __init__(self, fields):
        self.fields = list(fields)

    def read(self, row):
        """`row` as `{column: cell}`, stated either by its columns' names or as its cells in their
        declared order."""
        return row if isinstance(row, dict) else dict(zip([f.key for f in self.fields], row))


class F(object):
    """One field of one deal or one price factor.

    `type` says what the value IS: Text, Float, Integer or Date; one of `TOKENS`, whose wire form is
    that `utils` token - a Period, Percent or Basis scalar, or a table carried as a container; a
    plain Table of rows; a Container; or a market-data shape (Curve/Surface/Space). The widget and
    the `obj` token are derived from it when emitting `mapping`. A choice list, a flag's `Yes`/`No`
    among them, is a Text with fixed `values`. A table declares its columns as a `Row`. The name is
    the key an author writes.

    `convention` says the declared default is what OMISSION MEANS - `Pay_Timing: End`, a null
    calendar - so a deal completes it on a read by name. Unflagged, a
    default is a PLACEHOLDER: a number the panel shows that nobody means by leaving it out, and a
    deal missing one is refused by name rather than priced at it. A container declares none: its
    default is what its children offer (`offered`), a nested container's included.

    `bind` is STRUCTURAL by default. `bind='value'` says the engine reads this field's CONTENT and
    that nothing about discovery, tenor grids, process wiring, correlation or the code paths depends
    on it - see `partition_factor`. Declare it only from the consumption site: a wrong structural
    costs a recompile, a wrong value corrupts a plan silently.

    `sized` says the field is an AMOUNT of the instrument, so a position of q units prices it at q
    times what was written - a scalar, or a table column. `sized='magnitude'` is an amount the
    engine takes off another's magnitude - an amortisation step, whatever its principal's sign -
    so it scales with the position's size and never takes its sign. `side` marks a two-valued
    field saying which side the instrument is held on - every one a type marks flips for a
    negative position, its mirror; a type marking none holds one as its sizes signed.

    `settles` marks a date - a field, or a table's date column - the deal SETTLES cash on, one
    `Cash` per payment that day, which is what its diary announces (`declared_settlements`).

    `factors` names the price-factor types the field's value refers to; discovery finds a deal's
    factors through them (`declared_factors`), and a front end offers the book's factors of those
    types for it - a table's per column, as `settles` is.
    """
    # 'Surface' covers BOTH shaped types (a Space is a tenor-keyed surface), so a renderer branches
    # on the value's row arity, never on the token.
    WIDGET = {'Text': 'Text', 'Float': 'Float', 'Integer': 'Integer', 'Date': 'DatePicker',
              'Percent': 'Float', 'Basis': 'Float', 'Period': 'Text', **dict.fromkeys(BLANK_TABLE, 'Table'),
              'Container': 'Container', 'Curve': 'Curve', 'Surface': 'Surface', 'Space': 'Surface'}

    __slots__ = ('name', 'type', 'default', 'description', 'values', 'row', 'sub_fields', 'bind',
                 'convention', 'sized', 'side', 'settles', 'factors')

    def __init__(self, name, type, default=None, description=None, values=None, row=None,
                 sub_fields=None, bind=None, convention=False, sized=False, side=False, settles=(),
                 factors=()):
        self.name = name
        self.type = type
        self.default = offered(sub_fields) if sub_fields is not None else (
            BLANK.get(type) if default is None else default)
        self.description = description if description is not None else name.replace('_', ' ')
        self.values = values
        self.row = row
        self.sub_fields = sub_fields
        self.bind = bind
        # the declared default is what omission MEANS, rather than what a blank panel shows
        self.convention = convention
        # an amount of the instrument, and the field saying which side of it is held
        self.sized = sized
        self.side = side
        self.settles = (settles,) if isinstance(settles, Cash) else tuple(settles)
        # the price factor types a deal field names, which is how discovery finds a deal's factors
        self.factors = tuple(factors)

    @property
    def key(self):
        """The key an author writes in the JSON, which is what the descriptor is filed under."""
        return self.name

    def descriptor(self):
        """This field as a `mapping[...]['fields']` entry.

        `obj`, `col_names` and `sub_types` are derived from the type and the row rather than stored,
        which keeps the parallel lists from drifting apart.
        """
        widget = 'Dropdown' if self.values is not None else self.WIDGET[self.type]
        # a required field has no default to offer - it is blank until the author supplies it
        d = {'widget': widget, 'description': self.description,
             'value': '' if self.default is REQUIRED else self.default}
        if self.default is REQUIRED:
            d['required'] = True
        if self.convention:
            d['convention'] = True
        if self.sized:
            d['sized'] = self.sized
        if self.side:
            d['side'] = True
        if self.settles:
            d['settles'] = [cash._asdict() for cash in self.settles]
        if self.factors:
            d['factors'] = list(self.factors)
        if self.values is not None:
            d['values'] = self.values
        if self.bind is not None:
            d['bind'] = self.bind
        if self.type in TOKENS:
            d['obj'] = self.type
        if self.row is not None:
            if self.type == 'Table':
                d['obj'] = [OBJ_TOKEN[f.type] for f in self.row.fields]
            d['col_names'] = [f.name for f in self.row.fields]
            d['sub_types'] = [{'type': 'dropdown', 'source': f.values} if f.values is not None
                              else dict(WIDGET_FORMAT[f.type]) for f in self.row.fields]
            if any(f.settles for f in self.row.fields):
                d['settles'] = {f.name: [cash._asdict() for cash in f.settles]
                                for f in self.row.fields if f.settles}
            if any(f.factors for f in self.row.fields):
                d['factors'] = {f.name: list(f.factors) for f in self.row.fields if f.factors}
        if self.sub_fields is not None:
            # a container holds its children, rather than naming entries in a store beside it
            d['sub_fields'] = {f.key: f.descriptor() for f in self.sub_fields}
        return d


class Group(object):
    """A named, reusable block of fields - what `mapping` calls a section.

    Shared blocks (`Admin`, `FXAdmin`) are module-level constants; a class's own is
    `<ClassName>.Fields` by convention, built by `own()`. A section declares the title the desk sees
    on its card.
    """
    __slots__ = ('name', 'title', 'fields')

    def __init__(self, name, title, fields):
        self.name = name
        self.title = title
        self.fields = list(fields)


class Answer(object):
    """What the service answers a reader - a screen's table, a row of it, a verdict - declared as a
    subclass whose `fields` name each key one answer carries, REQUIRED where every answer of its
    kind carries the key and a null convention where one carries it only where it applies. A key
    holding rows or an object of its own declares them as `sub_fields`; one keyed by data (a
    currency, an act) declares none, and its sentence says what keys it."""
    fields = []


def own(cls_name, fields, role='Fields', title='Terms'):
    """A class's own block, named the way `mapping`'s sections are and titled `Terms` unless the
    declaration states another."""
    return Group('{}.{}'.format(cls_name, role), title, fields)


def declared_fields(cls):
    """Every field a class declares, by the key an author writes - inherited declarations included,
    each of a deal's groups in turn or a calculation's flat list, which is the reading `mapping`
    composes a type's sections from."""
    return {f.key: f for entry in getattr(cls, 'fields', [])
            for f in (entry.fields if isinstance(entry, Group) else [entry])}


def declared_factors(cls):
    """`{field: [factor types]}` for every field a class declares naming a price factor, a nested
    one by its path through its container and table (`utils.get_fieldname`'s key): what discovery
    looks a deal's factors up by."""
    found = {}

    def walk(fields, path):
        for f in fields:
            key = path + (f.key,)
            if f.factors:
                found[key if path else f.key] = list(f.factors)
            walk(list(f.sub_fields or []) + (f.row.fields if f.row is not None else []), key)
    walk(declared_fields(cls).values(), ())
    return found


def flipped(field, value):
    """`value` read from the other side under `field`'s declaration: the other of two values, or
    among more the one differing from it in its first token alone (`Up_And_In` is `Down_And_In`)."""
    if len(field.values) == 2:
        return field.values[1] if value == field.values[0] else field.values[0]
    rest = value.split('_', 1)[1:]
    return next(other for other in field.values
                if other != value and other.split('_', 1)[1:] == rest)


def required_fields(cls):
    """Every field a class declares REQUIRED, inherited declarations included."""
    return [key for key, f in declared_fields(cls).items() if f.default is REQUIRED]


def declared_settlements(cls):
    """`[(key, column, cash)]` - every date `cls` declares it settles on: a field's `key`, or a
    table's with the `column` its rows carry the date in, and each `Cash` paid that day. Read off
    the most specific group declaring any, so a type's own block stands in place of a shared one it
    lists - a binary's own settlement date in place of the expiry its option base declares."""
    for group in reversed(getattr(cls, 'fields', []) or []):
        found = [(f.key, None, cash) for f in group.fields for cash in f.settles] + [
            (f.key, position, cash) for f in group.fields if f.row is not None
            for position, column in enumerate(f.row.fields) for cash in column.settles]
        if found:
            return found
    return []


def tenor_fields(cls):
    """`[(key, column, cash)]` - where a deal of type `cls` states the days it settles, expires or
    matures on: the settlement dates it declares, then every field it declares for an expiry or a
    maturity that settles nothing, with `cash` None."""
    declared = declared_settlements(cls)
    return declared + [(key, None, None) for key in declared_fields(cls)
                       if key.endswith(('Expiry_Date', 'Maturity_Date'))
                       and all(entry[0] != key for entry in declared)]


def settlement_days(fields, declared):
    """`(key, column, cash, position, day)` for every day `fields` states under `declared` - a
    field's own, or each row's in a table's column - an unstated one read off the field its `Cash`
    names instead, and None where that states none either."""
    for key, column, cash in declared:
        days = [fields.get(key)] if column is None else [
            row[column] for row in fields.get(key) or []]
        for position, day in enumerate(days):
            if not stated(day) and cash is not None and cash.otherwise:
                day = fields.get(cash.otherwise)
            yield key, column, cash, position, day if stated(day) else None


def stated(value):
    """Whether a field holds what its author stated, rather than what one left out reads as: a
    null, a blank string, an empty table or container. A number is stated, zero included, and so is
    a bool, which an author writes as any other value and `value_message` judges as one."""
    return isinstance(value, numbers.Number) or bool(value)


def index_named(fields, terms, base=None):
    """`{index: power}` - the price factors an observation of this deal is OF, spelled as the engine
    spells a factor name, `EquityPrice.SPX` or `InterestRate.ZAR`, at the power each enters the
    level it observes; empty where the type names none. A pair's legs are rates against `base`,
    the book's base currency, whose own rate is one: `FxRate.<other>` for a base-relative pair,
    both legs for a cross, and none where the base is not known."""
    keys = () if terms is None else terms.index if isinstance(terms.index, tuple) else (terms.index,)
    named = [fields.get(key) for key in keys]
    if not keys or not all(named) or terms.unless and fields.get(terms.unless[0]) == terms.unless[1] \
            or len(keys) > 1 and not base:
        return {}
    return {'{}.{}'.format(terms.family, '.'.join(utils.check_rate_name(name))): power
            for name, power in zip(named, (1, -1)) if len(keys) == 1 or
            utils.check_rate_name(name) != utils.check_rate_name(base)}


def instrument_fields(deal_type):
    """Every JSON key one deal TYPE declares, off the emitted store - the reading a wire block's
    `Object` reaches, and the descriptors `describe_instrument_type` publishes."""
    return sorted(key for section in mapping['Instrument']['types'].get(deal_type, ())
                  for key in mapping['Instrument']['sections'][section])


def offered(fields):
    """`{key: default}` for every field among `fields` that offers one: `REQUIRED` has nothing to
    offer, and a null is offered where the declaration says omission means it (`convention=True`)."""
    return {f.key: f.default for f in fields
            if f.default is not REQUIRED and (f.default is not None or f.convention)}


def declared_defaults(cls, params):
    """A block completed by its own declarations (`declared_fields`, a deal's groups included) -
    the `F` default under every key the author omitted that `offered` offers, so a reader may index
    directly. Mutable defaults are deep-copied per call."""
    merged = {key: copy.deepcopy(default)
              for key, default in offered(declared_fields(cls).values()).items()}
    merged.update(params)
    return merged


def declared_block(fields, block):
    """`block` completed by `fields` as `declared_defaults` completes a class's, and every container
    it states, or a convention container it omits, completed by that container's own children, so
    a reader indexes any key a stated block offers at any depth; any other container left unstated
    stays absent."""
    merged = {key: copy.deepcopy(default) for key, default in offered(
        [f for f in fields if f.sub_fields is None]).items()}
    merged.update(block)
    for f in fields:
        stated = block.get(f.key, {} if f.convention else None)
        if f.sub_fields is not None and isinstance(stated, dict):
            merged[f.key] = declared_block(f.sub_fields, stated)
    return merged


def engine_default(field):
    """One declared default in the form the ENGINE reads, not the form a widget shows.

    A blank table is the string `'null'`, a period `'3M'`, a rate a whole number of percent, a
    credit support list its wire token, so a default reaching a pricer is converted exactly as the
    loader converts that field's wire form. A blank Text or Date stays blank: `Expiry_Date`
    declares `''` and reaches a comparison as a `str`. A container's is its children's, each
    converted.
    """
    if field.sub_fields is not None:
        return {child.key: engine_default(child) for child in field.sub_fields
                if child.key in field.default}
    if field.type == 'CreditSupportList':
        return utils.CreditSupportList(field.default['.CreditSupportList'])
    if field.type in BLANK_TABLE:
        return BLANK_TABLE[field.type]() if field.default == 'null' else copy.deepcopy(field.default)
    if field.type == 'Period':
        return utils.parse_period(field.default)
    if field.type == 'Percent':
        return utils.Percent(field.default)
    if field.type == 'Basis':
        return utils.Basis(field.default)
    return copy.deepcopy(field.default)


def deal_defaults(cls):
    """Every CONVENTION a deal class declares, in engine form - what a read by name completes from.

    A placeholder is absent here: its declared default is what a blank panel shows, and answering
    `FXBarrierOption.Strike_Price` 0.0 turns a schema-invalid block into a plausible wrong number -
    741.53 against the 78.93 the author meant. Built once per class, kept on it beside each
    container's children's conventions (`_child_defaults`), and never handed out directly.
    """
    if '_convention_defaults' not in cls.__dict__:
        fields = [f for group in getattr(cls, 'fields', []) or [] for f in group.fields]
        cls._convention_defaults = {f.key: engine_default(f) for f in fields if f.convention}
        cls._child_defaults = {f.key: {c.key: engine_default(c) for c in f.sub_fields if c.convention}
                               for f in fields if any(c.convention for c in f.sub_fields or ())}
    return cls._convention_defaults


class DealFields(dict):
    """A deal's authored block, completed on a READ BY NAME from its own class's declarations.

    `field[key]` falls through to `deal_defaults` for a CONVENTION the author omitted or does not
    state (`stated`) - null, as a file states a field it does not set, blank, as a front end sends
    an empty box, or an empty table or container, a credit support list of no rows specifying no
    amount - and a stated container's to its children's. A
    placeholder still raises, because completing one silently
    prices a schema-invalid block - which is what `validate_instrument` refuses by name at booking
    instead. Everything else is exactly what the author wrote - `get`, `in`, iteration, `len`, the
    JSON round trip, and therefore `plan_hash` and the factor universe. A default answers a read;
    it does not enter the program.
    """

    def __init__(self, params=(), cls=None, declared=None):
        super(DealFields, self).__init__(params)
        self.declared = deal_defaults(cls) if cls is not None else declared or {}
        self.furnished = {}
        for key, children in getattr(cls, '_child_defaults', {}).items():
            if isinstance(self.get(key), dict):
                self[key] = DealFields(self[key], declared=children)

    def __getitem__(self, key):
        value = super(DealFields, self).__getitem__(key)
        return self.__missing__(key) if not stated(value) and key in self.declared else value

    def __missing__(self, key):
        if key not in self.declared:
            raise KeyError(key)
        # deep-copied on first read, so a mutable default is this deal's own and never the class's
        return self.furnished.setdefault(key, copy.deepcopy(self.declared[key]))

    def read(self, key, otherwise=None):
        """What `key` states, else the convention its type declares, else `otherwise`: an omitted
        key and one not `stated` alike, on a type declaring the key or none."""
        return next((value for value in (self.get(key), self.declared.get(key)) if stated(value)),
                    otherwise)


def value_message(field, value):
    """What one authored value gets wrong against its own declaration, or None.

    A wire tag is the author's spelling and the loader has already turned it into what the engine
    reads, so a bare string where a date belongs survives decoding unchanged - which is what naming
    the wire form is for. A `bool` is not a number, `True` pricing as 1.0, a field declaring
    `values` accepts nothing outside them, and a Text declaring `factors` holds a factor's name,
    which discovery splits on its dots. A value not `stated` is read against nothing: an
    optional field declares an empty default, and a required one missing is a different message.
    """
    if not stated(value):
        return None
    if field.values is not None and value not in field.values:
        return '{} is {!r}, not one of {}'.format(field.key, value, ', '.join(field.values))
    wanted = AUTHORED.get(field.type)
    if field.type == 'Text' and field.factors:
        wanted = ((str,), 'the name of a price factor ({})'.format(', '.join(field.factors)))
    if wanted is None or (not isinstance(value, bool) and isinstance(value, wanted[0])):
        return None
    return '{} must be {}, not {!r}'.format(field.key, wanted[1], value)


def unreadable(deal):
    """Whether any value this deal carries is not what its own declaration says it must be.

    What a walk over a deal's dates and amounts cannot be taken over: a date that stayed a string
    compares against no Timestamp, a string amount concatenates. A field left out is not one of
    these - it is absent, and the walk leaves out a deal whose dates read one by name.
    """
    declared = declared_fields(type(deal))
    return any(value_message(declared[key], value)
               for key, value in deal.field.items() if key in declared)


def validate_block(cls, block):
    """Messages for one block - a deal's or a calculation's - against `cls`'s declarations, in their
    order; empty when they have nothing to say.

    The declarations give the fields an author MUST STATE and what every authored value has to BE.
    A REQUIRED field is missing where it is not `stated`, having no default to be confused with; a
    PLACEHOLDER - any other declared default the class does not call a convention - is missing when
    it is ABSENT, NULL OR A BLANK STRING, an empty container being some placeholders' own default.
    Either way `Swap_Rate: 0.0` is a rate a benchmark states while a null or a blank is what a front
    end round-trips for an empty box, and `Swap_Rate` unsaid is a swap with no fixed leg. Every
    other value is judged (`value_message`).
    """
    messages = []
    for key, field in declared_fields(cls).items():
        value = block.get(key)
        message = missing(field, value) or value_message(field, value)
        if message:
            messages.append(message)
    return messages


def missing(field, value):
    """What `value` leaves missing of `field` where its author must state it, or None: a REQUIRED
    field not `stated` is required, and a placeholder null or blank is not stated."""
    if unstated(field, value):
        return '{} is required'.format(field.key)
    if value in (None, '') and field.default is not None and not field.convention:
        return '{} is not stated'.format(field.key)
    return None


def unstated(field, value):
    """Whether `value` leaves `field` unstated where its declaration makes the author state it: a
    REQUIRED field not `stated`, which no read of its block survives."""
    return field.default is REQUIRED and not stated(value)


def stated_messages(owner, fields, block, known=()):
    """What `block` states that its declarations refuse: a key `owner` does not declare, nor
    `known` admits, a blank where a menu wants a choice, a value that is not what its field
    declares, and a container's keys, or a table row's stated by its columns' names, against its
    children - the judge of a block laid over another, whose absences are the other's."""
    declared = {f.key: f for f in fields}
    roster = ', '.join(sorted(set(declared).union(known)))
    messages = ['{} declares no {} - it declares {}'.format(owner, key, roster)
                for key in sorted(set(block).difference(declared, known))]
    for key in sorted(set(block).intersection(declared)):
        field, value = declared[key], block[key]
        if field.sub_fields and isinstance(value, dict):
            messages += stated_messages(key, field.sub_fields, value)
        elif field.row is not None and isinstance(value, list):
            # a positional row (a list of cells) is its columns in order, not a block
            logging.debug('%s: %d row(s) judged by their columns', key, len(value))
            messages += [message for row in value if isinstance(row, dict)
                         for message in stated_messages(key, field.row.fields, row)]
        elif not stated(value) and field.values is not None:
            messages.append('{} is blank, not one of {}'.format(key, ', '.join(field.values)))
        else:
            messages.append(value_message(field, value))
    return [message for message in messages if message]


def validate_instrument(deal):
    """Authoring-time messages for one constructed deal: its block judged by `validate_block`, then
    a rule spanning several fields, which is code in the class's own `validate()`. `validate` is
    looked up normally rather than own-attr-only, unlike `fields`, so an alias subclass inherits the
    rules. Nothing in the valuation path calls this; a message never stops a deal.
    """
    own = getattr(deal, 'validate', None)
    return validate_block(type(deal), deal.field) + (list(own()) if own else [])


def stated_descriptor(field, completed=False):
    """One field's descriptor, carrying `required` where a block leaving it out is refused
    (`missing`): judged as authored, a deal's or a structure ticket's, every placeholder; judged
    once `declared_defaults` has `completed` it, a calculation's, a placeholder declared blank."""
    d = field.descriptor()
    if missing(field, offered([field]).get(field.key) if completed else None):
        d['required'] = True
    return d


def emit_instrument(module):
    """The `types`, `sections`, `containers`, `vernacular` and `titles` of `mapping['Instrument']`,
    from the classes.

    Scans `module` for classes declaring their own `fields` list. Own-attr only, so a subclass
    inheriting its parent's declaration is not a second deal type. Declaration order is the UI's
    layout order. A section OWNS its descriptors, so `Payment_Timing` is `Touch`/`Expiry` on a
    one-touch and `End`/`Begin`/`Discounted` on a cashflow leg and both are right. `containers` is
    read off `Deal.accepts_children`, so a client renders it without importing the engine, and
    `vernacular` off each type's own plain names - never a parent's, as `observes` is read.
    """
    types, sections, containers, vernacular, titles = {}, {}, [], {}, {}
    for deal_type, cls in vars(module).items():
        groups = cls.__dict__.get('fields') if isinstance(cls, type) else None
        if not isinstance(groups, list):
            continue
        types[deal_type] = [g.name for g in groups]
        vernacular[deal_type] = cls.__dict__.get('vernacular')
        if getattr(cls, 'accepts_children', False):
            containers.append(deal_type)
        for g in groups:
            sections.setdefault(g.name, {f.key: stated_descriptor(f) for f in g.fields})
            titles.setdefault(g.name, g.title)
    return types, sections, sorted(containers), vernacular, titles


def declarations(module, attribute):
    """`{deal type: declaration}`, off each type's OWN `attribute` - never a parent's."""
    return {deal_type: cls.__dict__[attribute] for deal_type, cls in vars(module).items()
            if isinstance(cls, type) and cls.__dict__.get(attribute) is not None}


def factor_fields(module):
    """`{factor_type: {json_key: F}}` - each factor type's own declarations, which the partition
    and the emitted store both read, so neither can drift."""
    return {factor_type: {f.key: f for f in cls.__dict__['fields']}
            for factor_type, cls in vars(module).items()
            if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)}


def emit_factor(module):
    """The `types` of `mapping['Factor']` - each factor TYPE holding its own descriptors.

    A `Price Factors` block is one flat dict, so the type IS that list's descriptors, keyed by the
    JSON key. Own-attr only, matching `emit_instrument`.
    """
    return {factor_type: {key: f.descriptor() for key, f in fields.items()}
            for factor_type, fields in factor_fields(module).items()}


def emit_process(module, factor_types):
    """The `types` of `mapping['Process']`, and the `Process_factor_map` beside it.

    A process is a class declaring `fields` AND `factor_types`; the calibration classes share this
    module and declare `fields` and `model_type` - see `emit_calibration`. Own-attr only.

    `Process_factor_map` is the same declaration read the other way round. Every factor type is a
    key, including the ones no process drives, because a missing key is a KeyError not an empty menu.
    """
    declared = [(name, cls) for name, cls in vars(module).items()
                if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)
                and 'factor_types' in cls.__dict__]
    factor_map = {factor_type: [] for factor_type in factor_types}
    for name, cls in declared:
        for factor_type in cls.__dict__['factor_types']:
            factor_map[factor_type].append(name)
    types = {name: {f.key: f.descriptor() for f in cls.__dict__['fields']} for name, cls in declared}
    return types, factor_map


def emit_interpolation(module):
    """The `Interpolation_factor_map` beside the Factor store, from the factor declarations.

    `Interpolation` is NOT a key an author writes: `construct_factor` reads it out of the `Price
    Factor Interpolation` section and injects it, for the opted-in types only, so a class declares
    which METHODS it can be set to rather than an `F` for the block. Every `Factor1D` honours one,
    but only a routed type is given one, so publishing the rest would offer a setting the engine
    drops.
    """
    return {factor_type: list(cls.__dict__['interpolation_methods'])
            for factor_type, cls in vars(module).items()
            if isinstance(cls, type) and 'interpolation_methods' in cls.__dict__}


def emit_calculation(module):
    """The `types` of `mapping['Calculation']` - each calculation TYPE holding its own, keyed by
    its class name, the `Object` a job document writes, `required` on what a block completed by its
    declarations must still state."""
    return {cls.__name__: {f.key: stated_descriptor(f, completed=True)
                           for f in cls.__dict__['fields']}
            for cls in vars(module).values()
            if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)}


def emit_market_prices(module):
    """The `types` of `mapping['MarketPrices']` - each price FAMILY holding its own.

    Keyed by the `Market Prices` type string the engine selects work by, declared as
    `market_factor_type`: the block carries a `Prices` suffix and the class a `Parameters` one, so
    neither name recovers the other. Own-attr only, so a base declaring nothing is not a family.
    """
    return {cls.__dict__['market_factor_type']: {f.key: f.descriptor() for f in cls.__dict__['fields']}
            for cls in vars(module).values()
            if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)
            and 'market_factor_type' in cls.__dict__}


def emit_configuration(module, interpolation_default):
    """`mapping['Configuration']` - one declaration per market-data SECTION a book states its
    bootstrap in, keyed by the section's own name.

    A `Bootstrapper Configuration` entry is keyed by its family's name, the type it WRITES, and its
    dials are `Prices` - the stem of the `Market Prices` type it routes on - plus every scalar the
    family declares. A Table or a Container is the quote BLOCK's (the ladders and the instrument
    definitions), never the section's.

    `Price Factor Interpolation` REFERENCES the menu beside it rather than restating it, names both
    `ModelParams` halves - the `entry` one method per routed type is written in and the `rules` one
    factor's own scheme is, keyed by `key` off its dotted name - and states what a routed factor is
    built with where the section names neither.
    """
    entries = {}
    for cls in module.FAMILIES:
        stem = cls.market_factor_type[:-len('Prices')]
        dials = {PRICES_KEY: F(PRICES_KEY, 'Text', default=stem,
                               description='The Market Prices stem this entry routes on'
                               ).descriptor()}
        dials.update({f.key: f.descriptor() for f in cls.fields
                      if f.type not in ('Table', 'Container')})
        entries[cls.__name__] = {'fields': dials}
    return {'Bootstrapper Configuration': {'types': entries},
            'Price Factor Interpolation': {'entry': 'modeldefaults', 'rules': 'modelfilters',
                                           'key': 'id', 'menu': 'Interpolation_factor_map',
                                           'value': interpolation_default}}


def emit_calibration(module):
    """The `types` of `mapping['Calibration']` - each PROCESS holding its tuning block.

    Keyed by the stochastic-process class name, what a `Calibrations` entry is filed under, while
    the entry's own `Method` is the CALIBRATION class `construct_calibration_config` dispatches on.
    A class states the process it calibrates with `model_type`. `Method` is stamped from the class
    name rather than declared, so the dispatch key cannot drift from the class it dispatches to.
    """
    return {cls.__dict__['model_type']: dict(
        {'Method': F('Method', 'Text', default=name,
                     description='The calibration class to run for this model').descriptor()},
        **{f.key: f.descriptor() for f in cls.__dict__['fields']})
        for name, cls in vars(module).items()
        if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)
        and 'model_type' in cls.__dict__}


def emit_structures(base):
    """The `types` of `mapping['Structure']` - each subclass of `base`, a SALES structure, holding
    what it is made of.

    Keyed by the class name, the registry key `structures.structure_named` dispatches on, so a menu
    and the runner pricing the choice read the same word. `vernacular`, `fields` as descriptors and
    `recipe` as the readable step list are published for every structure, and then EITHER `legs`,
    where it is dealt one way, OR `variations` - each with the side of the pair its client buys, the
    parameters only it takes and its own legs - where it is dealt more. Never both, so a consumer
    reads which shape it has off the entry. A leg NAMES a declared `Instrument` type rather than
    expanding its schema, so the two cannot drift.

    A SELECTOR - one of `base.SELECTORS` - is published as one, with no `value`: it chooses which
    variation is being quoted rather than filling a leg, so a front end must not ask a client to
    state it like a parameter. It is the declared field OBJECT that says so and never its key, or a
    structure's own parameter that merely shares the name would be published as a selector -
    stripped of its value, and optional where it was declared required. Whether one MUST be stated
    is computed from the declarations rather than listed: `"required"` where some variation's own
    parameters do not tell it apart from another's (a strip's two forms name one level, so only the
    client's side can say which is dealt) and `"optional"` where naming the level is enough.
    """
    entries = {}
    for cls in base.__subclasses__():
        variations = cls.__dict__.get('variations')
        own = [{f.key for f in variation.fields} for variation in (variations or {}).values()]
        needed = any(one <= other for index, one in enumerate(own)
                     for other in own[index + 1:] + own[:index])
        fields = {}
        for f in cls.__dict__['fields']:
            published = stated_descriptor(f)
            if f in base.SELECTORS:
                published = dict({k: v for k, v in published.items() if k != 'value'},
                                 selector='required' if needed else 'optional')
            fields[f.key] = published
        entry = {'vernacular': cls.__dict__['vernacular'], 'fields': fields,
                 'recipe': [step.describe() for step in cls.__dict__['recipe']]}
        if 'variations' in cls.__dict__:
            entry['variations'] = {word: variation.descriptor()
                                   for word, variation in variations.items()}
        else:
            entry['legs'] = {leg.role: leg.descriptor() for leg in cls.__dict__['legs']}
        entries[cls.__name__] = entry
    return entries


def emit_answers(base):
    """The `types` of `mapping['Answer']` - each subclass of `base` holding the descriptors of the
    keys its answer carries, keyed by the class name, as a calculation type holds its own."""
    return {cls.__name__: {f.key: f.descriptor() for f in cls.fields}
            for cls in base.__subclasses__()}


def undeclared(node, path=()):
    """`[(store, type, key)]` - every field a store publishes at its top level offering no default:
    not required, not a convention and no value, so its reader can only find it missing. A
    container's children and a table's columns are reached through their field, never here."""
    found = []
    for key, child in node.items():
        if isinstance(child, dict) and 'widget' in child:
            if child.get('value') is None and not (child.get('required') or child.get('convention')):
                found.append((path[0], [p for p in path if p not in ('types', 'fields')][-1], key))
        elif isinstance(child, dict):
            found.extend(undeclared(child, path + (key,)))
    return found


def refuse_undeclared(stores):
    """Refuse at import, naming each, every top-level field `stores` publishes offering no default
    (`undeclared`) - the judge of each store where it is assembled."""
    found = undeclared(stores)
    if found:
        raise TypeError('a top-level field declares a default, REQUIRED or a convention: {}'.format(
            ', '.join('{} {}.{}'.format(*name) for name in found)))


def partition_factor(type_name, block):
    """Split one `Price Factors` block into `(structural, values)`.

    STRUCTURAL is the PLAN's half: everything discovery, the tenor grids, process wiring,
    correlation and the code paths read - every field unless its declaration says `bind='value'`, an
    undeclared field included, since the safe answer costs only a recompile.

    A shape-valued field splits INSIDE itself: structural keeps the coordinate columns, values takes
    the last one. A scalar shadows to `None`, which still says the key is THERE - the key SET is
    structural, so adding or dropping a field is a new plan.

    Exact inverse of `apply_values`: `apply_values(t, *partition_factor(t, block)) == block`.
    """
    declared = FACTOR_FIELDS.get(type_name, {})
    structural, values = dict(block), {}
    for key, content in block.items():
        field = declared.get(key)
        if field is None or field.bind != 'value':
            continue
        if field.type in SHAPED:
            structural[key] = utils.Curve(content.meta, content.array[:, :-1])
            values[key] = content.array[:, -1].tolist()
        else:
            structural[key] = None
            values[key] = content
    return structural, values


def apply_values(type_name, structural, values):
    """Put a values patch back onto a structural projection, returning the whole block.

    The caller owns the check that `values` names only value-bound fields - it holds the factor name.
    """
    declared = FACTOR_FIELDS[type_name]
    for key, f in declared.items():
        # a value-bound field absent from `values` stays a coordinate shell
        if f.bind == 'value' and key in structural and key not in values:
            logging.warning('%s.%s reconstructed without its values - left as a coordinate shell',
                            type_name, key)
    block = dict(structural)
    for key, content in values.items():
        if declared[key].type in SHAPED:
            coords = structural[key]
            content = utils.Curve(coords.meta, np.column_stack((coords.array, content)))
        block[key] = content
    return block


def quote_tables(module):
    """`(the table's key, its row's fields)` for every table a market-price family declares - the
    ONE walk the two derivations below are read off. Tables and containers alike, since the two
    `Points` families declare the same row two ways."""
    return [(f.key, f.row.fields if f.row is not None else f.sub_fields or [])
            for cls in vars(module).values()
            if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)
            and 'market_factor_type' in cls.__dict__
            for f in cls.__dict__['fields']]


def quote_containers(module):
    """The instrument keys whose ROWS travel the value plane - `MARKET_QUOTE_CONTAINERS`, read off
    the market-price families' own declarations.

    A field is a quote container when its row declares EVERY `MARKET_QUOTE_VALUES` key - a
    DECLARATION rather than a list of table names, so a family carrying only a mid stays wholly
    plan-side and one that grows the block joins by declaring it.
    """
    keys = set(MARKET_QUOTE_VALUES)
    return tuple(sorted({key for key, row in quote_tables(module)
                         if keys <= {c.key for c in row}}))


def quote_clocks(module):
    """The `MARKET_QUOTE_VALUES` keys that say WHEN a row was read rather than what it says -
    `MARKET_QUOTE_CLOCKS`, read off the same declarations.

    A stamp is the one value key declared as a `Date`, and it is derived rather than spelled so a
    family growing a second clock joins by declaring it.
    """
    return tuple(sorted({c.key for _, row in quote_tables(module) for c in row
                         if c.key in MARKET_QUOTE_VALUES and c.type == 'Date'}))


def value_clocks():
    """Every factor type's value-bound `Date` fields - `VALUE_CLOCKS`, the clocks that travel with
    a factor's numbers (`Quote_Timestamp` on a surface).

    Keyed by EVERY factor type, empty tuple included, so a name this map does not know is a market
    price rather than a factor and `without_clocks` needs no second test for which it is.
    """
    return {type_name: tuple(sorted(key for key, f in declared.items()
                                    if f.bind == 'value' and f.type == 'Date'))
            for type_name, declared in FACTOR_FIELDS.items()}


def without_clocks(patch):
    """A market values patch with its CLOCKS projected out - what `values_hash` is taken of.

    A MARKET'S IDENTITY IS ITS NUMBERS. When a board was read is data on the row and on the quote
    that cites it, so a tick delivering the same numbers under a later stamp is the same market and
    a rehash of it carries no information. Both clocks are read off the declarations rather than
    listed here: `VALUE_CLOCKS` on a price factor and `MARKET_QUOTE_CLOCKS` on a quote row.
    """
    projected = {}
    for name, values in patch.items():
        clocks = VALUE_CLOCKS.get(utils.check_rate_name(name)[0])
        if clocks is None:
            projected[name] = {container: [{key: cell for key, cell in row.items()
                                            if key not in MARKET_QUOTE_CLOCKS} for row in rows]
                               for container, rows in values.items()}
        else:
            projected[name] = {key: content for key, content in values.items()
                               if key not in clocks}
    return projected


def quote_table(family, block, market_price, key='Points'):
    """The quote ROWS of one `Market Prices` block, each completed by the row its `family` declares
    under `key` (`declared_block`), refused by name where the block carries none.

    A Table's declared blank is the string `'null'`, so a block completed from its declarations
    rather than authored carries that where a document carries rows, and every reader that walks
    the table walks the string instead. One read for all of them.
    """
    rows = block.get(key)
    if not isinstance(rows, list):
        found = repr(rows)
        raise ValueError(
            '{0} carries no {1} table, so there is nothing to fit: the block reads {2} where a '
            'list of quote rows belongs. Author the quotes under {1}, or drop the block'.format(
                market_price or 'A Market Prices block', key,
                found if len(found) < 48 else found[:45] + '...'))
    table = declared_fields(family)[key]
    return [declared_block(table.row.fields if table.row is not None else table.sub_fields, row)
            for row in rows]


def quote_rows(instrument):
    """`(container key, rows)` for the one quote table on this block that carries values, or
    `(None, None)` where the family quotes somewhere the value plane does not reach.

    The block names its own container - no family declares two - so this is a lookup, not a choice.
    A LIST or nothing: a table's declared default is the string `'null'`, and a block completed from
    its declarations rather than authored carries that string where a document carries rows.
    """
    for key in MARKET_QUOTE_CONTAINERS:
        rows = instrument.get(key)
        if rows and isinstance(rows, list):
            return key, rows
    return None, None


def quote_stamps(market):
    """Every clock the market data carries, in whatever wire form it holds them - a value-bound
    `Date` on a price factor and the stamp on each quote row.

    What a reader asks how old a BOARD is, and it is EXACTLY what `without_clocks` projects out of
    the values patch: one declaration answers both questions, so a book whose stamps live on the
    surface rather than on quote rows has an age for the same reason it has an identity. `market` is
    market data in the wire form an explicit block holds, whose two halves are read off
    `VALUE_CLOCKS` and `MARKET_QUOTE_CLOCKS` at call time the way `quote_rows` reads its own
    containers.
    """
    stamps = [block[key] for name, block in (market.get('Price Factors') or {}).items()
              for key in VALUE_CLOCKS.get(utils.check_rate_name(name)[0], ()) if block.get(key)]
    stamps.extend(row[key] for block in (market.get('Market Prices') or {}).values()
                  for row in quote_rows(block.get('instrument') or {})[1] or []
                  for key in MARKET_QUOTE_CLOCKS if row.get(key))
    return stamps


def partition_market_price(block):
    """Split one `Market Prices` block into `(structural, values)`.

    A block is the `{"instrument": {...}}` shape both the wire and `cfg.params['Market Prices']`
    carry. STRUCTURAL is everything but `MARKET_QUOTE_VALUES` on each quote row, because a moved
    node is a plan of its own; VALUES is one dict per quote row carrying exactly the value keys that
    row HAS a number for. Row ORDER aligns the two halves, so nothing is padded. Which table is the
    quote table is `MARKET_QUOTE_CONTAINERS`.

    A `null` is an ABSENCE, matching how `quote_delta` reads a null in a patch, so the round trip is
    an identity on every block whose value keys hold numbers. A family whose rows declare no value
    keys has an EMPTY values half and stays wholly plan-side.

    Value keys are DROPPED rather than shadowed to `None` - a deliberate divergence from
    `partition_factor`: a pillar that starts or stops being quoted two-sided is the same node of the
    same plan, which makes key-presence itself value-plane here.

    `apply_market_values` is the exact inverse, with the value keys landing last in each row.
    """
    container, points = quote_rows(block['instrument'])
    if not points:
        return dict(block), []
    values = [{key: point[key] for key in MARKET_QUOTE_VALUES if point.get(key) is not None}
              for point in points]
    structural = dict(block, instrument=dict(block['instrument'], **{container: [
        {key: content for key, content in point.items() if key not in MARKET_QUOTE_VALUES}
        for point in points]}))
    # a block no row of which carries a value key contributes nothing, exactly as one with no table
    return structural, values if any(values) else []


def apply_market_values(structural, values):
    """Put a values patch back onto a structural projection, returning the whole block.

    The caller owns the check that `values` names only `MARKET_QUOTE_VALUES` - it holds the block
    name. Held here: row order is the only thing pairing the two halves, so a `zip` over mismatched
    lengths would drop quotes with no refusal anywhere.
    """
    if not values:
        return dict(structural)
    instrument = structural['instrument']
    container, points = quote_rows(instrument)
    if len(values) != len(points or []):
        raise ValueError('a values half of {} row(s) against {} quote row(s) - row ORDER is what '
                         'pairs the two halves, so the caller must align them'.format(
                             len(values), len(points or [])))
    return dict(structural, instrument=dict(instrument, **{container: [
        dict(point, **row) for point, row in zip(points, values)]}))


# Shared field blocks - the groups a class lists rather than inherits.
CASHFLOWLISTDEAL = Group('CashflowListDeal.Fields', 'Cashflow list', [
    F('Repo_Rate', 'Text', default='', convention=True, factors=['InterestRate']),
    F('Description', 'Text', default='', convention=True),
    F('Buy_Sell', 'Text', default='Buy', values=['Buy', 'Sell'], side=True),
    F('Settlement_Date', 'Date', default='', convention=True),
    F('Settlement_Rate', 'Text', default='', convention=True, factors=['InterestRate']),
    F('Investment_Horizon', 'Date', default='', convention=True,
      description='The day a holding of the list ends, paid its cashflows as they fall to that day and '
                  'closed out on it at its value, blank for the list held to its last payment')
])

EQUITYOPTIONBASE = Group('EquityOptionBase.Fields', 'Equity option', [
    F('Buy_Sell', 'Text', default='Buy', values=['Buy', 'Sell'], side=True),
    F('Equity', 'Text', default='', factors=['EquityPrice', 'DividendRate']),
    F('Equity_Volatility', 'Text', default='', factors=['EquityPriceVol']),
    F('Expiry_Date', 'Date', default='', settles=Cash('Payoff_Currency')),
    F('Option_Type', 'Text', default='Call', values=['Call', 'Put']),
    F('Payoff_Currency', 'Text', default='', convention=True, factors=['FxRate']),
    F('Strike_Price', 'Float', default=0.0),
    F('Dividends', 'Text', default='', convention=True, factors=['DividendRate'],
      description='The dividend curve the option reads, the base equity\'s own when blank')
])

#: An equity option's SA-CCR exposure, on its Units of the share (`Exposure`).
EQUITY_OPTION = Exposure('Units', underlying='Equity', long=('Buy_Sell', 'Buy'), strike='Strike_Price',
                         expiry='Expiry_Date', call=('Option_Type', 'Call'))

#: The print an option's expiry fixed at, `[[Expiry_Date, print]]` - stated where the expiry is
#: behind the base date, since a payoff settling after it is on that print and not on today's spot.
EXPIRY_PRINT = F('Price_Fixing', 'DateValueList', default='null', convention=True,
                 row=Row([F('Date', 'Date'), F('Value', 'Float')]))

#: How often a barrier is watched, one declaration for every type that carries one.
BARRIER_MONITORING = F('Barrier_Monitoring_Frequency', 'Period', default='0M', convention=True,
                       description='How often the barrier is observed, 0M meaning continuously')

#: An FX strike or barrier is a level of the rate the ENGINE prices, never the pair's market
#: quote - said on every FX field that carries one, since the declarations are what a model reads
#: before it books.
FX_AXIS = ('{} on the ENGINE axis: the reporting currency per unit of Underlying_Currency, so a '
           'USDZAR level of 17.50 on a USD book is authored as 1/17.50. solve_structure takes FX '
           'strikes in market terms and crosses the axis itself')

#: What every FX option is written on: the pair, its vol and discount curve, the side and the strike.
FXOPTIONBASE = Group('FXOptionBase.Fields', 'FX option', [
    F('Currency', 'Text', default='', factors=['FxRate']),
    F('Underlying_Currency', 'Text', default='', factors=['FxRate']),
    F('Discount_Rate', 'Text', default=REQUIRED, factors=['InterestRate']),
    F('FX_Volatility', 'Text', default='', factors=['FXVol']),
    F('Buy_Sell', 'Text', default='Buy', values=['Buy', 'Sell'], side=True),
    F('Option_Type', 'Text', default='Call', values=['Call', 'Put']),
    F('Strike_Price', 'Float', default=REQUIRED, description=FX_AXIS.format('Strike price'))
])

#: An FX option's SA-CCR exposure, on its Underlying_Amount of the currency it is on (`Exposure`).
FX_OPTION = Exposure('Underlying_Amount', 'Underlying_Currency', 'Currency', long=('Buy_Sell', 'Buy'),
                     strike='Strike_Price', expiry='Expiry_Date', call=('Option_Type', 'Call'))

#: How an option is exercised and settled, and whether it is written on the forward.
OPTION_STYLE = Group('OptionStyle', 'Exercise and settlement', [
    F('Option_Style', 'Text', default='European', convention=True, values=['European', 'American']),
    F('Settlement_Style', 'Text', default='Physical', convention=True, values=['Physical', 'Cash']),
    F('Option_On_Forward', 'Text', default='No', convention=True, values=['Yes', 'No'])
])

#: An FX option is exercised at expiry, the one style the FX pricers price; a section of its own
#: name, since the store files a section by it.
FX_OPTION_STYLE = Group('FXOptionStyle', 'Exercise and settlement', [
    F('Option_Style', 'Text', default='European', convention=True, values=['European'])
] + OPTION_STYLE.fields[1:])

#: What every touch is, whatever it watches: the side, the cash it pays and the barrier's side and
#: monitoring - a one-touch also declaring when it pays, a no-touch paying at expiry alone.
TOUCH = Group('Touch', 'Touch terms', [
    F('Buy_Sell', 'Text', default='Buy', values=['Buy', 'Sell'], side=True),
    F('Cash_Payoff', 'Float', default=REQUIRED, sized=True),
    BARRIER_MONITORING,
    F('Barrier_Type', 'Text', default='Up', values=['Up', 'Down'])
])

#: What a touch on an equity share watches: the share, its surface and the barrier on it.
EQUITY_TOUCH = own('EquityOneTouchOption', [
    F('Payoff_Currency', 'Text', default='', convention=True, factors=['FxRate']),
    F('Equity', 'Text', default='', factors=['EquityPrice', 'DividendRate']),
    F('Payoff_Type', 'Text', default='Standard', convention=True, values=['Standard', 'Quanto', 'Compo']),
    F('Barrier_Dates', 'Table', default='null', convention=True, row=Row([F('Date', 'Date')])),
    F('Barrier_Price', 'Float', default=0.0),
    F('Expiry_Date', 'Date', default='', settles=Cash('Payoff_Currency')),
    F('Equity_Volatility', 'Text', default='', factors=['EquityPriceVol'])
])

#: What a touch on a commodity reference price watches: the equity touch's barrier on the
#: reference's fixing, paid in `Currency`.
COMMODITY_TOUCH = own('CommodityOneTouchOption', [
    F('Payoff_Type', 'Text', default='Standard', convention=True, values=['Standard', 'Quanto', 'Compo']),
    F('Barrier_Dates', 'Table', default='null', convention=True, row=Row([F('Date', 'Date')])),
    F('Barrier_Price', 'Float', default=0.0),
    F('Expiry_Date', 'Date', default='', settles=Cash('Currency')),
    F('Reference_Type', 'Text', default='', factors=['ReferencePrice']),
    F('Reference_Volatility', 'Text', default='', factors=['CommodityPriceVol'])
])

#: What a touch on an exchange rate watches: the pair, its surface and a barrier on the engine axis.
FX_TOUCH = own('FXOneTouchOption', [
    F('Payoff_Currency', 'Text', default='', convention=True, factors=['FxRate']),
    F('Underlying_Currency', 'Text', default='', factors=['FxRate']),
    F('Barrier_Price', 'Float', default=0.0,
      description=FX_AXIS.format('Barrier price')),
    F('Expiry_Date', 'Date', default=''),
    F('FX_Volatility', 'Text', default='', factors=['FXVol'])
])

QEDI_CUSTOMAUTOCALLSWAP = Group('QEDI_CustomAutoCallSwap.Fields', 'Autocall terms', [
    F('Price_Fixing', 'DateValueList', default='null', row=Row([F('Date', 'Date'), F('Value', 'Float')])),
    F('Barrier', 'Float', default=0.0, convention=True),
    F('Rebate', 'Float', default=0.0, convention=True,
      description='The fraction of the strike a breached put gives back, the put paying '
                  'S/K - 1 + Rebate of the notional, so 0 owes the whole loss below the strike'),
    F('Units', 'Float', default=0.0, sized=True),
    F('Barrier_Dates', 'Table', default='null', convention=True, row=Row([F('Date', 'Date')]),
      description="The put barrier's observation dates, each a coupon date or a price fixing in a "
                  "coupon's window, the put paying on that coupon's date"),
    F('Autocall_Coupons', 'DateValueList', default='null', row=Row([
        F('Date', 'Date', settles=Cash('Payoff_Currency')), F('Value', 'Float')])),
    F('Coupon_Observations', 'Table', default='null', convention=True,
      row=Row([F('Coupon', 'Date'), F('Observation', 'Date')]),
      description='Which price fixing each coupon is observed on, one row per coupon; absent, a '
                  'coupon observes every fixing after its predecessor up to and including its own '
                  'date'),
    F('Autocall_Thresholds', 'DateValueList', default='null', row=Row([F('Date', 'Date'), F('Value', 'Float')])),
    F('Payoff_Type', 'Text', default='Standard', convention=True, values=['Standard', 'Quanto', 'Compo']),
    F('FixFXRate', 'Float', default=1.0, convention=True,
      description='The fixed rate a quanto converts its payoff at, payoff currency per unit of '
                  "the underlying's currency, read under a Quanto Payoff_Type alone"),
    F('Barrier_Observation', 'Text', default='Spot', convention=True, values=['Spot', 'Average'],
      description="Where the put barrier is observed - the barrier date's own spot, or the "
                  "arithmetic average of the coupon window it falls in")
])

QEDI_CUSTOMSWAP = Group('QEDI_CustomSwap.Fields', 'Swap leg', [
    F('Forecast_Rate', 'Text', default=REQUIRED, factors=['InterestRate']),
    F('Floating_Margin', 'Basis', default=0.0, convention=True),
    F('Reset_Frequency', 'Period', default='3M', convention=True),
    F('Autocall_Floating', 'DateValueList', default='null', convention=True,
      row=Row([F('Date', 'Date'), F('Value', 'Float')]),
      description="The swap leg's payment dates, a period's amount read only once it has started - "
                  'a later period is forecast off Forecast_Rate plus Floating_Margin')
])

ADMIN = Group('Admin', 'Admin', [
    F('Object', 'Text', default=REQUIRED,
      description='The deal TYPE this block is, spelled as the engine names it'),
    F('Reference', 'Text', default='', convention=True),
    F('MtM', 'Text', default='', convention=True),
    F('Sales_Margin', 'Float', default=0.0, convention=True,
      description='What the desk charged for this ticket over the mid, in Sales_Margin_Currency '
                  'and positive when the desk earns it, a RECORD nothing is priced off'),
    F('Sales_Margin_Currency', 'Text', default='', convention=True,
      description='The currency Sales_Margin is stated in, which need not be one this deal '
                  'settles or discounts in'),
    F('Product_Class', 'Text', default='', convention=True,
      description='The ISDA SIMM product class this trade is margined under, RatesFX, Credit, '
                  'Equity or Commodity; blank is the one class its factors are of, which the SIMM '
                  'calculation reads off its walk, and a trade whose factors span two states one')
])

#: What a deal is priced in: the currency it settles and the curve it discounts on.
PRICING = Group('Pricing', 'Pricing', [
    F('Currency', 'Text', default=REQUIRED, factors=['FxRate']),
    F('Discount_Rate', 'Text', default=REQUIRED, factors=['InterestRate'])
])

#: How a floating index fixes: its tenor, the calendars it is read and published on, the offset to
#: the fixing and whether it resets in advance or in arrears.
FLOATING_INDEX = Group('FloatingIndex', 'Floating index', [
    F('Index_Tenor', 'Period', default='3M', convention=True),
    F('Index_Calendars', 'Text', default='', convention=True),
    F('Index_Publication_Calendars', 'Text', default='', convention=True,
      description='The calendar the index is published on, a reset reading the rate published on or '
                  'before its day so that the days of a daily index reading one rate are one reset, '
                  'and blank publishing every day'),
    F('Index_Offset', 'Integer', default=0, convention=True),
    F('Reset_Type', 'Text', default='Standard', convention=True, values=['Standard', 'Advance', 'Arrears'],
      description="Standard fixes each reset on its day, Arrears one reset period later (a period's end "
                  "where it holds one reset) and Advance one reset period earlier (the previous "
                  "period's start, the first period's a leg period before its own)")
])

#: When a coupon pays, the one statement of a leg's `Payment_Timing` and a swap's `Pay_Timing` and
#: `Receive_Timing`.
TIMING = ("End pays a period's amount at its end, Begin at its start, and Discounted at its start "
          'discounted over the period at its own rate, the fixing on a floating leg and the fixed '
          'rate on a fixed one')

#: How a coupon schedule is built: the accrual basis and calendars, when and how a coupon pays, the
#: stub dates and the amortisation.
COUPON_SCHEDULE = Group('CouponSchedule', 'Coupon schedule', [
    F('Accrual_Day_Count', 'Text', default='ACT_365', convention=True, values=DAY_COUNTS),
    F('Accrual_Calendars', 'Text', default='', convention=True),
    F('Payment_Calendars', 'Text', default='', convention=True),
    F('Payment_Timing', 'Text', default='End', convention=True, values=['End', 'Begin', 'Discounted'],
      description=TIMING),
    F('Payment_Offset', 'Integer', default=0, convention=True),
    F('First_Coupon_Date', 'Date', default='', convention=True),
    F('Penultimate_Coupon_Date', 'Date', default='', convention=True),
    F('Amortisation', 'DateList', default='null', convention=True,
      row=Row([F('Date', 'Date'), F('Amount', 'Float', sized='magnitude')]))
])

#: What a cap and a floor both are - every term but the strike, which each names (`optionlet`).
CAP_FLOOR = Group('CapFloor', 'Cap/floor terms', [
    F('Buy_Sell', 'Text', default='Buy', values=['Buy', 'Sell'], side=True),
    F('Forecast_Rate', 'Text', default=REQUIRED, factors=['InterestRate']),
    F('Known_Rates', 'DateList', default='null', convention=True,
      row=Row([F('Date', 'Date'), F('Amount', 'Float')])),
    F('Maturity_Date', 'Date', default=''),
    F('Effective_Date', 'Date', default=''),
    F('Averaging_Method', 'Text', default='Average_Rate', convention=True,
      values=['Average_Interest', 'Average_Rate', 'Pre_Aggregation', 'Post_Aggregation']),
    F('Payment_Interval', 'Period', default='3M', convention=True),
    F('Reset_Frequency', 'Period', default='3M', convention=True),
    F('Discount_Rate_Volatility', 'Text', default='', convention=True, factors=['InterestRateVol']),
    F('Forecast_Rate_Volatility', 'Text', default='', convention=True, factors=['InterestRateVol']),
    F('Principal', 'Float', default=1000000.0, convention=True, sized=True)
])

FX_ADMIN = Group('FXAdmin', 'FX conventions', [
    F('Trade_Date', 'Date', default='', convention=True),
    F('Delivery_Date', 'Date', default=REQUIRED, description='The day the payoff is paid',
      settles=Cash('Payoff_Currency')),
    F('Structure_Reference', 'Text', default='', convention=True)
])

#: The FX conventions of a strip settling on its own schedule, which never reads its delivery date.
FX_STRIP_ADMIN = Group('FXStripAdmin', 'FX conventions', [
    FX_ADMIN.fields[0], F('Delivery_Date', 'Date', default='', convention=True,
                          settles=Cash('Payoff_Currency', otherwise='Expiry_Date')), FX_ADMIN.fields[2]])

#: The columns every option quote carries, whatever the family.
OPTION_QUOTE = [F('Expiry_Date', 'Date'), F('Strike', 'Float', description='0 reads the forward'),
                F('Option_Type', 'Text', values=['Call', 'Put']), F('Units', 'Float'),
                F('Weight', 'Float', description='Relative weight in the objective'),
                F('Quoted_Market_Value', 'Float',
                  description='The quote, read per Quote_Type; 0 reads the vol surface')]

#: The EVIDENCE beside a mid: the two-way the print was dealt on and its clock. A row carrying these
#: declares all four `MARKET_QUOTE_VALUES`, which is what `quote_containers` reads to put that table
#: on the value plane. Read by NOTHING in any fit - the mid is what every objective is posed
#: against; they are declared so a machine-fetched quote has somewhere to put what it saw.
QUOTE_TWO_WAY = [
    F('Quoted_Bid', 'Float',
      description='The bid side of this quote, in the same unit as the mid, optional and never '
                  'read by the fit'),
    F('Quoted_Ask', 'Float',
      description='The offer side, the pair of Quoted_Bid, optional and never read by the fit'),
    F('Timestamp', 'Date', default='',
      description='When this quote was seen, stored and reported but never read by the fit')]


# ---------------------------------------------------------------------------------------
# The wire-form document tree: the verbs that read and edit a JOB DOCUMENT as it sits on
# disk, before any of it becomes an engine object. They read this module's own vocabulary
# and nothing else, and every reader of them is outside config.

def job_children(document):
    """The root `Children` list of a job document in wire form - the ONE read of the deal tree's
    root, so a document that is not a job refuses by name rather than raising on a missing key."""
    try:
        children = document['Calc']['Deals']['Deals']['Children']
    except (KeyError, TypeError):
        children = None
    if not isinstance(children, list):
        raise ValueError('not a job document - no Calc.Deals.Deals.Children')
    return children


def explicit(document):
    """The market a wire-form job states in its own body, `MergeMarketData.ExplicitMarketData` - a
    live reference into the document, which a market edit writes in place."""
    return document['Calc']['MergeMarketData']['ExplicitMarketData']


def walk(nodes, descend=None, path=()):
    """Every node of a tree kept under `Children` - a wire job's, a constructed one's, a
    benchmark block's - as `(deal_path, node)`, depth first, a node before what is under it.
    `descend(node)` says whether to go under a node, everywhere where None; the node itself is
    yielded either way, so a rule that skips a node whole tests it again on what comes out. The
    positional path ('0/2/1') is a node's identity, References not being unique in a book."""
    for position, node in enumerate(nodes):
        deal_path = path + (position,)
        yield '/'.join(map(str, deal_path)), node
        if descend is None or descend(node):
            yield from walk(node.get('Children', ()), descend, deal_path)


def walk_job_deals(children, descend=None):
    """`walk` over a wire-form job, from the document or from a `Children` list."""
    return walk(job_children(children) if isinstance(children, dict) else children, descend)


def is_set(node):
    """Whether a wire-form node is a `NettingCollateralSet`."""
    return node['Instrument']['.Deal'].get('Object') == 'NettingCollateralSet'


def ignored(node):
    """Whether a node is one its file ignores, stating `Ignore` as `'True'`."""
    return node.get('Ignore') == 'True'


def netting_sets(document):
    """`[(deal_path, node)]` for every `NettingCollateralSet` a wire-form job carries, in book
    order, however deep a container nests it."""
    return [(deal_path, node) for deal_path, node in walk_job_deals(document) if is_set(node)]


def leaves(nodes):
    """Every node under `nodes` with no children of its own, a node with none being its own."""
    return (node for _, node in walk(nodes) if not node.get('Children'))


def live_deals(children):
    """Whether anything under `children` prices: a deal the file does not ignore, however deep in
    what holds it. A node holding children prices what they price, and its own terms only where it
    settles in their place (`Deal.settles_children`), as the engine compiles it; one holding none
    prices its terms, save a netting set or a structure, which only frame. A book closed out, or
    of frames holding nothing, answers as an empty one."""
    def live(node):
        kind = node['Instrument']['.Deal'].get('Object')
        if node.get('Children'):
            return live_deals(node['Children']) or getattr(
                vars(instruments).get(kind), 'settles_children', False)
        return kind not in ('NettingCollateralSet', 'StructuredDeal')
    return any(node.get('Ignore') != 'True' and live(node) for node in children)


def leaf_deals(node):
    """The deals a constructed deal-tree node prices - itself, or its children's if a container."""
    return [leaf['Instrument'] for leaf in leaves([node])]


def completed(block):
    """A wire instrument tree that answers a read by name the way a constructed deal does, legs
    included: a block stating only its terms completed through the one seam a `default=` reaches a
    deal by. Completion answers a read, so the block still holds exactly the keys it was authored
    with."""
    node = DealFields(block, getattr(instruments, block['Object'], None))
    if block.get('Children'):
        node['Children'] = [completed(child) for child in block['Children']]
    return node


def splice_deal(document, deal, parent_reference=None):
    """Append `deal` to a wire-form job document IN PLACE and return the new node's `deal_path`.

    The node is `{'Instrument': {'.Deal': deal}}`, gaining an empty `Children` when the booked type
    is itself a container. A COMPOSED deal - one arriving with node-shaped legs under its own
    `Children`, the way `structures.quote` hands a structure back - has them lifted onto the node,
    because the engine walks `node['Children']` and never inside the deal block. The insertion point
    is the root, or the single node whose Reference is `parent_reference`; an unknown, ambiguous or
    non-container parent refuses by name.
    """
    children = job_children(document)
    containers = mapping['Instrument']['containers']
    parent_path = ''
    if parent_reference is not None:
        found = [(deal_path, node) for deal_path, node in walk_job_deals(children)
                 if node['Instrument']['.Deal'].get('Reference') == parent_reference]
        if len(found) != 1:
            raise ValueError('{} deals carry Reference {!r} - a parent must be unique'.format(
                len(found) or 'no', parent_reference))
        parent_path, parent = found[0]
        parent_type = parent['Instrument']['.Deal'].get('Object')
        if parent_type not in containers:
            raise ValueError('{!r} is a {}, which takes no children'.format(
                parent_reference, parent_type))
        children = parent.setdefault('Children', [])
    deal = dict(deal)
    composed = deal.pop('Children', None)
    node = {'Instrument': {'.Deal': deal}}
    if composed:
        node['Children'] = composed
    elif deal.get('Object') in containers:
        node['Children'] = []
    children.append(node)
    position = str(len(children) - 1)
    return '{}/{}'.format(parent_path, position) if parent_path else position


def _positions(deal_path):
    """A `deal_path` as index steps. Negative positions refuse rather than silently resolving
    from the end - a wrong path must never quietly name a different deal."""
    positions = [int(p) for p in str(deal_path).split('/')]
    if any(p < 0 for p in positions):
        raise ValueError
    return positions


def deal_at(document, deal_path):
    """The node at a positional `deal_path` - a live reference into the document, which is what
    an amendment edits in place."""
    children = job_children(document)
    try:
        node = None
        for position in _positions(deal_path):
            node = children[position]
            children = node.get('Children', [])
        return node
    except (ValueError, IndexError):
        raise ValueError('no deal at path {!r}'.format(deal_path))


def ancestors(document, deal_path):
    """`[(deal_path, node)]` for every node `deal_path` sits inside, outermost first."""
    positions = str(deal_path).split('/')
    return [(path, deal_at(document, path)) for path in
            ('/'.join(positions[:depth]) for depth in range(1, len(positions)))]


def remove_deal(document, deal_path):
    """Remove and return the node at a positional `deal_path`, in place - the whole subtree goes
    with it, which is what deleting a structure means."""
    children = job_children(document)
    try:
        positions = _positions(deal_path)
        for position in positions[:-1]:
            children = children[position]['Children']
        return children.pop(positions[-1])
    except (ValueError, KeyError, IndexError):
        raise ValueError('no deal at path {!r}'.format(deal_path))


def instrument_of(node):
    """The canonical TERMS of a booked node - the deal block with its legs written back under it.
    One reading, used by the booking, the amendment and the compile alike, so an amended container
    is an amendment of the instrument that was booked rather than of a different spelling of it."""
    deal = dict(node['Instrument']['.Deal'])
    if node.get('Children'):
        deal['Children'] = node['Children']
    return deal


def quote_plan(block):
    """A `Market Prices` block less its value plane - the half a tick may NOT move, and what two
    blocks are compared on to tell a re-quote from a re-authoring."""
    instrument = dict(block['instrument'])
    container, points = quote_rows(instrument)
    if container is not None:
        instrument[container] = [{key: value for key, value in point.items()
                                  if key not in MARKET_QUOTE_VALUES} for point in points]
    return instrument


def update_market_quote(document, name, block):
    """Install or update one `Market Prices` block in a wire-form job document, in place.

    An update is VALUE-ONLY, for every family at once: everything except each quote row's
    `Quoted_Market_Value`, `Quoted_Bid`/`Quoted_Ask` and `Timestamp` must stand, because the pillar
    set, the expiries, the strikes, the conventions and the tolerances are STRUCTURE - a plan and a
    pinned grid hang off them, so a moved node is a re-authoring, never a tick. A two-way is
    value-side for the reason the mid is. That line is `MARKET_QUOTE_VALUES` and which table
    carries it is `quote_rows`, both read here rather than kept as a second copy of the split
    `plan_hash` and `market_patch` take. Returns 'installed' or 'updated'.
    """
    if not isinstance(block, dict) or 'instrument' not in block:
        raise ValueError('{}: a Market Prices block is {{"instrument": {{...}}}}'.format(name))
    prices = explicit(document).setdefault('Market Prices', {})
    if name in prices:
        if quote_plan(prices[name]) != quote_plan(block):
            raise ValueError('{}: structure differs from the installed block - a moved node is a '
                             'new plan; re-author it deliberately'.format(name))
        prices[name] = block
        return 'updated'
    prices[name] = block
    return 'installed'


def sniff_indent(text, default=2):
    """A JSON file's own indent, so a rewrite is a diff of the change and nothing else."""
    found = re.search(r'\n( +)"', text)
    return len(found.group(1)) if found else default


def tables_of(results):
    """Every table in a `Results` tree, flat, under the path that names it.

    `cashflows` and `scenarios` are dicts of tables, so they arrive as `cashflows/ZAR` and
    `scenarios/FxRate.ZAR`. The flat form is what a per-RESULT-CLASS tolerance is declared against.
    """
    tables = {}
    for name, value in results.items():
        if isinstance(value, dict) and '.DataFrame' not in value:
            tables.update({'{}/{}'.format(name, path): table
                           for path, table in tables_of(value).items()})
        else:
            tables[name] = value
    return tables


# The declaring modules import `F` from here, so the assembly must come after the vocabulary above.
from . import bootstrappers, calculation, instruments, riskfactors, stochasticprocess  # noqa: E402
# structures is last: its legs name Instrument types, meaningful only beside an emitted store
from . import structures  # noqa: E402

#: Which table on a block carries the value plane - a row that DECLARES the four value keys,
#: whatever the table is called (`partition_market_price` is the one reader); which of those keys
#: is a CLOCK; and which value-bound field of each factor type is one - read at call time by
#: `without_clocks`. All off the declarations, now that the families are imported.
MARKET_QUOTE_CONTAINERS = quote_containers(bootstrappers)
MARKET_QUOTE_CLOCKS = quote_clocks(bootstrappers)

#: The registries the store and the partition read, each off its declarations - read at call time
#: through this module, never bound by name at import, as the families import from here.
OBSERVES = declarations(instruments, 'observes')
#: Each type's `Exposure` components, a tuple of one where it declares one.
EXPOSURES = {kind: (terms,) if isinstance(terms, Exposure) else terms
             for kind, terms in declarations(instruments, 'exposure').items()}
FACTOR_FIELDS = factor_fields(riskfactors)
_types, _sections, _containers, _vernacular, _titles = emit_instrument(instruments)
_factor_types = emit_factor(riskfactors)
VALUE_CLOCKS = value_clocks()
_process_types, _process_factor_map = emit_process(stochasticprocess, _factor_types)

#: The blank value of a table COLUMN, keyed by its declared `obj` token. A shape is never a column,
#: so a blank curve or surface is in `BLANK` instead, keyed by type.
default = {
    'Integer': 0,
    'Float': 0.0,
    'Percent': 0.0,
    'Text': '',
    'DateList': 'null',
    'CreditSupportList': '[[1,0]]',
    'DatePicker': ''
}

#: Every JSON store a front end renders from. Only `System` and the create-deal menu are
#: hand-written; the rest is emitted from the declarations on the classes.
mapping = {
    # keyed by the PROCESS; its `Method` names the calibration class the engine dispatches on
    'Calibration': {'types': emit_calibration(stochasticprocess)},
    # keyed by the `Object` string a job document writes
    'Calculation': {'types': emit_calculation(calculation)},
    # a factor TYPE holds its own descriptors, and so does a process type
    'Factor': {'types': _factor_types},
    'Process': {'types': _process_types},
    # a price FAMILY holds its own, keyed by the type string the engine selects work by; `values`
    # is the quote-row plane `update_market_quote` refuses against, so a client ticks what the
    # engine calls a value without spelling one of the four names
    'MarketPrices': {'types': emit_market_prices(bootstrappers),
                     'values': list(MARKET_QUOTE_VALUES)},
    # the two market-data sections a book states its bootstrap in, and what each entry may carry
    'Configuration': emit_configuration(bootstrappers, riskfactors.INTERPOLATION_DEFAULT),
    # a SALES structure holds its vernacular, parameters, legs and recipe
    'Structure': {'types': emit_structures(structures.Structure)},
    # the desk's quoting mandate, a section of the job beside `Calculation`
    structures.Structure.POLICY.name: {
        'fields': {f.key: f.descriptor() for f in structures.Structure.POLICY.fields}},
    # the UI's two menus, the same declarations read the other way round
    'Process_factor_map': _process_factor_map,
    'Interpolation_factor_map': emit_interpolation(riskfactors),
    # hand-written: its one "type" is a UI panel, and `System Parameters` is consumed by `Config`
    'System': {
        'fields': {
            'Base_Currency': {'widget': 'Text', 'description': 'Base Currency', 'value': 'USD'},
            'Base_Date': {'widget': 'DatePicker', 'description': 'Base Date',
                          'value': default['DatePicker']},
            'Exclude_Deals_With_Missing_Market_Data': {
                'widget': 'Dropdown', 'value': 'Yes', 'values': ['Yes', 'No'],
                'description': 'Exclude Deals With Missing Market Data'},
            'Correlations_Healing_Method': {
                'widget': 'Dropdown', 'value': 'Eigenvalue_Raising',
                'values': ['Eigenvalue_Raising', 'Alternating_Projections'],
                'description': 'Correlations Healing Method'}
        },
        'types': {
            'Config':
                ['Base_Currency', 'Base_Date', 'Exclude_Deals_With_Missing_Market_Data',
                 'Correlations_Healing_Method']
        }
    },
    'Instrument': {
        # the create-deal menu, the one hand-kept part of the store; whether a type holds children
        # is `Deal.accepts_children`, emitted as `containers` below
        'groups': {
            'New Structure': ['NettingCollateralSet', 'StructuredDeal', 'PriceSwapDeal'],
            'New Interest Rate Derivative':
                ['FixedCashflowDeal', 'CFFixedListDeal', 'CFFixedInterestListDeal',
                 'CFFloatingInterestListDeal', 'DepositDeal', 'CapDeal', 'FRADeal',
                 'FloorDeal', 'SwapInterestDeal', 'SwaptionDeal',
                 'YieldInflationCashflowListDeal', 'CashAccountDeal'],
            'New FX Derivative':
                ['FXNonDeliverableForward', 'FXForwardDeal', 'FXOptionDeal', 'FXBinaryOption',
                 'FXDiscreteExplicitAsianOption', 'FXOneTouchOption', 'FXNoTouchOption',
                 'FXBarrierOption', 'FXSwapDeal',
                 'MtMCrossCurrencySwapDeal', 'FXTARFOptionDeal', 'FXAccumulatorOptionDeal',
                 'FXExtendableForwardDeal',
                 'FXDiscreteExplicitDoubleAsianOption', 'FXPartialTimeBarrierOption',
                 'FXRangeAccrualDeal'],
            'New Energy Derivative':
                ['FloatingEnergyDeal', 'FixedEnergyDeal', 'EnergySingleOption',
                 'CommodityDigitalOption', 'CommodityOneTouchOption', 'CommodityNoTouchOption',
                 'CommodityBarrierOption', 'CommodityForwardDeal', 'CommodityFutureDeal',
                 'CommodityAveragePriceSwapDeal'],
            'New Equity Derivative':
                ['EquityDeal', 'EquitySwapLeg', 'EquityForwardDeal',
                 'EquityOptionDeal', 'EquityBinaryOption',
                 'EquityOneTouchOption', 'EquityNoTouchOption', 'QEDI_CustomAutoCallSwap',
                 'QEDI_CustomAutoCallSwap_V2', 'EquitySwapletListDeal',
                 'EquityBarrierOption', 'EquityBarrierBinaryOption',
                 'EquityDiscreteExplicitAsianOption'],
            'New Credit Derivative': ['DealDefaultSwap', 'CreditNthToDefault']
        },
        'sections': _sections,
        # the title the desk sees on each section's card
        'titles': _titles,
        'types': _types,
        'containers': _containers,
        # the plain names a desk says for each type
        'vernacular': _vernacular
    }
}

refuse_undeclared(mapping)
