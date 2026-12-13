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

"""The field vocabulary (`F`, `Group`), the completion and the judges of a block against its
declarations, the emitters building every store of `mapping` off the classes, and the verbs reading
and editing a wire-form job. `mapping` is assembled at the bottom, because the declaring modules
import `F` from here.
"""

import copy
import logging
import numbers
import re
import reprlib
from collections import namedtuple

import numpy as np
import pandas as pd

from . import utils


#: What a field declares where it states no `default` and no `shown` value: it must be stated.
UNSET = object()

#: What a declared `type` IS, every reading of a type off one row: the `widget` a front end draws
#: it with; the `token` a table's column of it is published as (`obj`) and the `format` that column
#: is drawn in; a shape's `blank`, the form a null declaration of it stands for, a curve having no
#: empty value; the `cell` a blank column of it holds; `engine`, the loader's conversion of its wire
#: form, a table's `'null'` its empty container; what a decoded value must be and the wire form to
#: name where it is not (`authored`); whether that wire form is the `utils` token of its own name,
#: which a field publishes as its `obj` (`wire`); and the `words` a reader is told it holds.
Type = namedtuple('Type', 'widget token format blank cell engine authored wire words',
                  defaults=(None, {}, None, None, None, None, False, None))
NUMBER = {'type': 'numeric', 'numericFormat': {'pattern': '0,0.00'}}
REAL = ((numbers.Real, utils.Scaled), 'a number')


def _table(empty):
    """The loader's reading of a table whose empty value is `empty()`: `'null'` that, else rows."""
    return lambda value: empty() if value == 'null' else copy.deepcopy(value)


TYPES = {
    'Text': Type('Text', 'Text', cell='', words='text'),
    'Float': Type('Float', 'Float', NUMBER, cell=0.0, authored=REAL, words='a number'),
    'Integer': Type('Integer', 'Integer', {'type': 'numeric', 'numericFormat': {'pattern': '0.'}},
                    cell=0, authored=REAL, words='a whole number'),
    'Date': Type('DatePicker', 'DatePicker', {'type': 'date', 'dateFormat': 'YYYY-MM-DD'}, cell='',
                 authored=((pd.Timestamp,), '{".Timestamp": "2027-01-15"}'), words='a day'),
    'Percent': Type('Float', 'Percent', {'type': 'numeric', 'numericFormat': {'pattern': '0.00 %'}},
                    cell=0.0, engine=utils.Percent, wire=True),
    'Basis': Type('Float', 'Basis', NUMBER, engine=utils.Basis, wire=True),
    'Period': Type('Text', 'Period', engine=utils.parse_period, wire=True),
    'Bool': Type('Bool', words='true or false'),
    'Table': Type('Table', 'ResetArray', engine=_table(list), words='a list'),
    'DateList': Type('Table', cell='null', engine=_table(lambda: utils.DateList({})), wire=True),
    'DateEqualList': Type('Table', engine=_table(lambda: utils.DateEqualList([])), wire=True),
    'CreditSupportList': Type('Table', cell='[[1,0]]', wire=True, engine=lambda value: (
        utils.CreditSupportList(value['.CreditSupportList']))),
    'DateValueList': Type('Table', engine=_table(list), wire=True),
    'Container': Type('Container', 'Container', words='an object'),
    # 'Surface' draws BOTH surface types (a Space is a tenor-keyed surface), so a renderer branches
    # on the value's row arity, never on the widget
    'Curve': Type('Curve', blank='[{"label":"None", "data":[[0.0,0.0]]}]'),
    'Surface': Type('Surface', blank='[[0.0,1.0], [1.0,0.0]]'),
    'Space': Type('Surface', blank='{"0.0":[[0.0,0.0],[0.0,0.0]]}'),
}

#: The types whose content is a coordinate grid plus ONE value column - `[[tenor, rate], ...]`,
#: `[[moneyness, expiry, vol], ...]`. Only the last column is content, so `bind` splits the field.
SHAPED = tuple(name for name, kind in TYPES.items() if kind.blank)

#: The table types: a plain `Table`, or the `utils` container it is carried as.
TABLES = tuple(name for name, kind in TYPES.items() if kind.widget == 'Table')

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

#: One payment a date settles - the `pricing.cash_settle` call its pricer makes: the field naming the
#: `currency` (a blank one is the deal's own `Currency`), the field stating the `amount` where the
#: terms fix it - none where the payoff decides it - and its `sign`, 1 received and -1 paid.
#: `otherwise` is the date field it settles on where this one is blank.
Cash = namedtuple('Cash', 'currency amount sign otherwise', defaults=(None, 1.0, None))

#: What a deal type OBSERVES: `index` the field naming a fixing's factor, or a pair, first over
#: second, `family` its type, `table` the table its days are in and `column` the cell a print fills
#: there, none where its rows carry no level, `elects`/`expires` the choice and day an expiry vests,
#: `monitors` barrier days, `compo` the pair a Compo payoff's exchange rate is, first over second.
Observes = namedtuple('Observes', 'index family table column elects expires monitors compo',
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


class F(object):
    """One declared key, filed under its `name`, the key an author writes.

    `type` names what the value IS, its row of `TYPES` - Text, Float, Integer, Date, Bool, a
    token, a Table, a Container or a shape - which the widget and `obj` token derive from; a menu is
    a Text with `values`; `parts` are a table's columns in the order
    a row travels or a container's children, or name the answer declaring them.
    `default=X` says leaving the field out means X, which a read by name answers (`DealFields`);
    `shown=X` that it must be stated, a blank panel showing X, and neither that it must be stated
    with nothing to show (`required`, `missing`). A container's `{}` is what its children offer.
    `bind='value'` says nothing structural - discovery, tenor grids, process wiring, correlation, a
    code path - reads the content (`partition_factor`): declared from the consumption site alone,
    since a wrong structural costs a recompile and a wrong value corrupts a plan silently.
    `sized` marks an amount a position of q units scales q times, `'magnitude'` one taken off
    another amount's magnitude and never signed; `side` a two-valued field a short flips, a type
    marking none holding a short as its sizes signed. `settles` marks a date the deal settles cash
    on, one `Cash` per payment (`declared_settlements`); `factors` the price-factor types a value
    names, which discovery (`declared_factors`) and a front end's picker read, a table's per column.
    """
    __slots__ = ('name', 'type', 'default', 'shown', 'description', 'values', 'parts', 'bind',
                 'sized', 'side', 'settles', 'factors')

    def __init__(self, name, type, default=UNSET, shown=UNSET, description=None, values=None,
                 parts=None, bind=None, sized=False, side=False, settles=(), factors=()):
        self.name = name
        self.type = type
        self.parts = tuple(parts) if isinstance(parts, (list, tuple)) else parts
        # a container's `{}` is what its children offer, and a shape's null its blank form
        self.default, self.shown = (
            offered(self.parts) if holds(self) and value == {}
            else TYPES[type].blank if value is None and TYPES[type].blank else value
            for value in (default, shown))
        self.description = description
        self.values = values
        self.bind = bind
        # an amount of the instrument, and the field saying which side of it is held
        self.sized = sized
        self.side = side
        self.settles = (settles,) if isinstance(settles, Cash) else tuple(settles)
        # the price factor types a deal field names, which is how discovery finds a deal's factors
        self.factors = tuple(factors)

    @property
    def offer(self):
        """What a block leaving this field out is completed with: its default, else the value it is
        shown at, else `UNSET`."""
        return self.shown if self.default is UNSET else self.default

    def descriptor(self):
        """This field as a `mapping[...]['fields']` entry: a table's columns as its `columns`, each
        its name, type, sentence and menu, beside the `obj`, `col_names` and `sub_types` a grid
        draws them by, a container's children as its `sub_fields`, or the `answer` naming the keys
        it holds."""
        widget = 'Dropdown' if self.values is not None else TYPES[self.type].widget
        d = {'widget': widget, 'description': self.description,
             'value': '' if self.offer is UNSET else self.offer}
        if required(self):
            d['required'] = True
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
        if TYPES[self.type].wire:
            d['obj'] = self.type
        if isinstance(self.parts, type):
            d['answer'] = self.parts.__name__
        elif self.parts is not None and self.type == 'Container':
            d['sub_fields'] = descriptors(self.parts)
        elif self.parts is not None:
            if self.type == 'Table':
                d['obj'] = [TYPES[f.type].token for f in self.parts]
            d['col_names'] = [f.name for f in self.parts]
            d['columns'] = [dict({'name': f.name, 'type': f.type, 'description': f.description},
                                 **({} if f.values is None else {'values': f.values}))
                            for f in self.parts]
            d['sub_types'] = [{'type': 'dropdown', 'source': f.values} if f.values is not None
                              else dict(TYPES[f.type].format) for f in self.parts]
            if any(f.settles for f in self.parts):
                d['settles'] = {f.name: [cash._asdict() for cash in f.settles]
                                for f in self.parts if f.settles}
            if any(f.factors for f in self.parts):
                d['factors'] = {f.name: list(f.factors) for f in self.parts if f.factors}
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
    subclass whose `fields` name each key one answer carries, with no default where every answer
    of its kind carries the key and `default=None` where one carries it only where it applies. A key
    holding an object of its own declares its keys as its `parts`, and one holding another answer's
    rows or object names that answer, which `/schema` publishes as its `answer`; one keyed by data
    (a currency, an act) declares none, and its sentence says what keys it."""
    fields = []


def parts_of(field):
    """The fields `field` holds: a container's children, a table's columns, or the keys of the
    answer it names; none where it holds none."""
    return field.parts.fields if isinstance(field.parts, type) else field.parts or ()


def holds(field):
    """Whether `field` is a container declaring its children, which completion reaches into."""
    return field.type == 'Container' and field.parts is not None


def read_row(columns, row):
    """A table's `row` as `{column: cell}`, stated either by its `columns`' names or as its cells in
    their declared order."""
    return row if isinstance(row, dict) else dict(zip([f.name for f in columns], row))


class DealFields(dict):
    """A deal's authored block, completed on a READ BY NAME from its class's declarations:
    `field[key]` falls through to its class's `defaults` for a default the deal does not state
    (`stated`), and a stated container's to its children's (`deal_defaults`). A field only `shown`
    still raises, refused by name at booking (`validate_instrument`). `get`, `in`, iteration, `len`
    and the JSON round trip, so `plan_hash` and the factor universe, see exactly what the author
    wrote: a default answers a read and never enters the program.
    """

    def __init__(self, params=(), cls=None, declared=None):
        super(DealFields, self).__init__(params)
        self.declared = cls.defaults if cls is not None else declared or {}
        self.furnished = {}
        for key, children in getattr(cls, 'child_defaults', {}).items():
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
        """What `key` states, else the default its type declares, else `otherwise`: an omitted
        key and one not `stated` alike, on a type declaring the key or none."""
        return next((value for value in (self.get(key), self.declared.get(key)) if stated(value)),
                    otherwise)


def own(cls_name, fields, role='Fields', title='Terms'):
    """A class's own block, named the way `mapping`'s sections are and titled `Terms` unless the
    declaration states another."""
    return Group('{}.{}'.format(cls_name, role), title, fields)


def declared_fields(cls):
    """Every field a class declares, by the key an author writes - inherited declarations included,
    each of a deal's groups in turn or a calculation's flat list, which is the reading `mapping`
    composes a type's sections from."""
    return {f.name: f for entry in getattr(cls, 'fields', [])
            for f in (entry.fields if isinstance(entry, Group) else [entry])}


def value_bound(cls, field):
    """Whether `cls` declares `field` with `bind='value'` - read only at pricing time so mutating
    it on a compiled deal re-evaluates without recompiling."""
    decl = declared_fields(cls).get(field)
    return decl is not None and decl.bind == 'value'


def declared_factors(cls):
    """`{field: [factor types]}` for every field a class declares naming a price factor, a nested
    one by its path through its container and table (`utils.get_fieldname`'s key): what discovery
    looks a deal's factors up by."""
    found = {}

    def walk(fields, path):
        for f in fields:
            key = path + (f.name,)
            if f.factors:
                found[key if path else f.name] = list(f.factors)
            walk(parts_of(f), key)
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


def required(field):
    """Whether a block must state `field`: it declares no `default` for leaving it out to mean."""
    return field.default is UNSET


def declared_settlements(cls):
    """`[(key, column, cash)]` - every date `cls` declares it settles on: a field's `key`, or a
    table's with the `column` its rows carry the date in, and each `Cash` paid that day. Read off
    the most specific group declaring any, so a type's own block stands in place of a shared one it
    lists - a binary's own settlement date in place of the expiry its option base declares."""
    for group in reversed(getattr(cls, 'fields', []) or []):
        found = [(f.name, None, cash) for f in group.fields for cash in f.settles] + [
            (f.name, position, cash) for f in group.fields if f.type in TABLES
            for position, column in enumerate(parts_of(f)) for cash in column.settles]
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
    both legs for a cross, and none where the base is not known. A `Compo` payoff observes the
    index times the exchange rate its type's `compo` pair names where the two currencies differ,
    that pair's legs named as a pair's are."""
    keys = () if terms is None else terms.index if isinstance(terms.index, tuple) else (terms.index,)
    named = [fields.get(key) for key in keys]
    pair = [fields.get(key) for key in terms.compo] if keys and terms.compo and \
        fields.get('Payoff_Type') == 'Compo' else []
    crossed = pair if all(pair) and len({utils.check_rate_name(name) for name in pair}) == 2 else []
    if not keys or not all(named) or (len(keys) > 1 or crossed) and not base:
        return {}

    def legs(family, names):
        return {'{}.{}'.format(family, '.'.join(utils.check_rate_name(name))): power
                for name, power in zip(names, (1, -1)) if len(names) == 1 or
                utils.check_rate_name(name) != utils.check_rate_name(base)}
    return dict(legs(terms.family, named), **legs('FxRate', crossed))


def instrument_fields(deal_type):
    """Every JSON key one deal TYPE declares, off the emitted store - the reading a wire block's
    `Object` reaches, and the descriptors `describe_instrument_type` publishes."""
    return sorted(key for section in mapping['Instrument']['types'].get(deal_type, ())
                  for key in mapping['Instrument']['sections'][section])


def offered(fields):
    """`{key: value}` for every field among `fields` that offers one (`F.offer`); a field declaring
    neither a default nor a value it is shown at offers nothing."""
    return {f.name: f.offer for f in fields if f.offer is not UNSET}


def declared_defaults(cls, params):
    """`params` completed by the declarations of `cls` (`declared_fields`, a deal's groups
    included), each container it omits offered whole (`declared_block`)."""
    return declared_block(declared_fields(cls).values(), params, nested=False)


def declared_block(fields, block, nested=True):
    """`block` completed by `fields`, so a reader may index directly: a deep copy of the default
    `offered` under every key it omits, a container's whole unless `nested`. Nested, every container
    it states, or omits where it declares a default, is completed by its own children in turn, so a
    reader indexes any key a stated block offers at any depth, and any other left unstated stays
    absent."""
    merged = {key: copy.deepcopy(default) for key, default in offered(
        [f for f in fields if not (nested and holds(f))]).items()}
    merged.update(block)
    for f in fields if nested else ():
        stated = block.get(f.name, None if required(f) else {})
        if holds(f) and isinstance(stated, dict):
            merged[f.name] = declared_block(f.parts, stated)
    return merged


def engine_default(field):
    """One declared default in the form the engine reads, converted as the loader converts the
    field's wire form - a blank table, a period, a rate, a credit support list - a container's its
    children's; a blank Text or Date stays blank."""
    value, convert = field.offer, TYPES[field.type].engine
    if holds(field):
        return {child.name: engine_default(child) for child in field.parts if child.name in value}
    return convert(value) if convert else copy.deepcopy(value)


def deal_defaults(cls):
    """`(defaults, children's)`: every default a deal class declares, in engine form - what a read
    by name completes from, a value a field is only `shown` at never among them - and each
    container's children's, which `Deal` keeps on each class it declares."""
    fields = [f for group in getattr(cls, 'fields', []) or [] for f in group.fields]
    return ({f.name: engine_default(f) for f in fields if not required(f)},
            {f.name: {c.name: engine_default(c) for c in f.parts if not required(c)}
             for f in fields if holds(f) and not all(map(required, f.parts))})


def value_message(field, value, rows=None):
    """What one authored value gets wrong against its own declaration, or None: a value outside its
    `values`, a value not what its `type` is once decoded, a bool where a number belongs among them,
    naming the wire form to write (`Type.authored`), or a Text naming a price factor that is no name.
    A value not `stated` is judged by nothing here: what it leaves out is `missing`'s. A shaped
    field's patch is its value column, `rows` numbers where its coordinates hold `rows`.
    """
    if rows is not None:
        numbered = isinstance(value, list) and len(value) == rows and all(
            isinstance(cell, numbers.Real) and not isinstance(cell, bool) for cell in value)
        return None if numbered else (
            '{} is patched as its value column, {} numbers - one for each row its coordinates '
            'hold - not {}'.format(field.name, rows, reprlib.repr(value)))
    if not stated(value):
        return None
    if field.values is not None and value not in field.values:
        return '{} is {!r}, not one of {}'.format(field.name, value, ', '.join(field.values))
    wanted = TYPES[field.type].authored
    if field.type == 'Text' and field.factors:
        wanted = ((str,), 'the name of a price factor ({})'.format(', '.join(field.factors)))
    if wanted is None or (not isinstance(value, bool) and isinstance(value, wanted[0])):
        return None
    return '{} must be {}, not {!r}'.format(field.name, wanted[1], value)


def unreadable(deal):
    """Whether any value this deal carries is not what its own declaration says it must be.

    What a walk over a deal's dates and amounts cannot be taken over: a date that stayed a string
    compares against no Timestamp, a string amount concatenates. A field left out is not one of
    these - it is absent, and the walk leaves out a deal whose dates read one by name.
    """
    declared = declared_fields(type(deal))
    return any(value_message(declared[key], value)
               for key, value in deal.field.items() if key in declared)


def validate_block(fields, block):
    """Messages for one block - a deal's, a calculation's or a ticket's - against the `fields` it
    declares, in their order, empty where they have nothing to say: what the block leaves `missing`,
    and every other value judged by `value_message`."""
    messages = []
    for field in fields:
        value = block.get(field.name)
        message = missing(field, value) or value_message(field, value)
        if message:
            messages.append(message)
    return messages


def missing(field, value):
    """What `value` leaves missing of `field` where its author must state it, or None: one it is
    `unstated` in is required, and one only `shown` is not stated where null or blank."""
    if unstated(field, value):
        return '{} is required'.format(field.name)
    if value in (None, '') and required(field):
        return '{} is not stated'.format(field.name)
    return None


def unstated(field, value):
    """Whether `value` leaves `field` unstated where it declares neither a default nor a value it is
    `shown` at, which no read of its block survives."""
    return required(field) and field.shown is UNSET and not stated(value)


def stated_messages(owner, fields, block, known=()):
    """What `block` states that its declarations refuse: a key `owner` does not declare, nor
    `known` admits, a blank where a menu wants a choice, a value that is not what its field
    declares, and a container's keys, or a table row's stated by its columns' names, against its
    children - the judge of a block laid over another, whose absences are the other's."""
    declared = {f.name: f for f in fields}
    messages = ['{} declares no {} - it declares {}'.format(
        owner, key, ', '.join(sorted(set(declared).union(known))))
        for key in sorted(set(block).difference(declared, known))]
    for key in sorted(set(block).intersection(declared)):
        field, value = declared[key], block[key]
        if holds(field) and isinstance(value, dict):
            messages += stated_messages(key, field.parts, value)
        elif field.type in TABLES and field.parts and isinstance(value, list):
            # a positional row (a list of cells) is its columns in order, not a block
            logging.debug('%s: %d row(s) judged by their columns', key, len(value))
            messages += [message for row in value if isinstance(row, dict)
                         for message in stated_messages(key, field.parts, row)]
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
    return validate_block(declared_fields(type(deal)).values(), deal.field) + (
        list(own()) if own else [])


def refused_terms(deals):
    """`[(deal, sentences)]` for each of `deals` stating what the engine does not take, in the
    sentences `validate_instrument` names it with: a value outside its field's menu, and what its
    type's own rule (`validate`) says; never a field it leaves out. Each type's menus read once."""
    menus, found = {}, []
    for deal in deals:
        kind = type(deal)
        if kind not in menus:
            menus[kind] = [f for f in declared_fields(kind).values() if f.values is not None]
        own = getattr(deal, 'validate', None)
        said = [message for f in menus[kind] for message in [value_message(
            f, deal.field.get(f.name))] if message] + (list(own()) if own else [])
        if said:
            found.append((deal, said))
    return found


def declaring(module, attribute=None):
    """`[(name, class)]` for every class of `module` declaring its OWN `fields` list, and its own
    `attribute` where one is named - never a parent's, so a subclass inheriting a declaration is
    not a second type."""
    return [(name, cls) for name, cls in vars(module).items()
            if isinstance(cls, type) and isinstance(cls.__dict__.get('fields'), list)
            and (attribute is None or attribute in cls.__dict__)]


def deal_types(module):
    """`{name: class}` for every deal type of `module`: the class declaring its own `fields`, or for
    an ALIAS - a class stating its own `vernacular` and no `fields`, the type it subclasses under a
    name of its own - that type's class, whose declarations it reads."""
    return {name: next(c for c in cls.__mro__ if isinstance(vars(c).get('fields'), list))
            for name, cls in vars(module).items() if isinstance(cls, type)
            and isinstance(getattr(cls, 'fields', None), list)
            and ('fields' in vars(cls) or 'vernacular' in vars(cls))}


def descriptors(fields):
    """`{key: descriptor}` for `fields`, the form every store publishes a list of them in."""
    return {f.name: f.descriptor() for f in fields}


def emit_instrument(module):
    """The `types`, `sections`, `containers`, `vernacular` and `titles` of `mapping['Instrument']`,
    off each class declaring its own `fields` (`declaring`), in the declaration order the UI lays
    out. A section owns its descriptors, so one key may mean two things on two types; `containers`
    reads `Deal.accepts_children`, and `vernacular` each type's own plain names, never a parent's.
    """
    types, sections, containers, vernacular, titles = {}, {}, [], {}, {}
    for deal_type, cls in deal_types(module).items():
        groups = cls.__dict__['fields']
        types[deal_type] = [g.name for g in groups]
        vernacular[deal_type] = vars(module)[deal_type].__dict__.get('vernacular')
        if getattr(cls, 'accepts_children', False):
            containers.append(deal_type)
        for g in groups:
            sections.setdefault(g.name, descriptors(g.fields))
            titles.setdefault(g.name, g.title)
    return types, sections, sorted(containers), vernacular, titles


def declarations(classes, attribute):
    """`{name: declaration}`, off each of `classes`' OWN `attribute` - never a parent's."""
    return {name: cls.__dict__[attribute] for name, cls in classes.items()
            if isinstance(cls, type) and cls.__dict__.get(attribute) is not None}


def factor_fields(module):
    """`{factor_type: {json_key: F}}` - each factor type's own declarations, which the partition
    and the emitted store both read, so neither can drift."""
    return {factor_type: {f.name: f for f in cls.__dict__['fields']}
            for factor_type, cls in declaring(module)}


def emit_factor(module):
    """The `types` of `mapping['Factor']`: each factor type its own flat list's descriptors, a
    `Price Factors` block being one flat dict."""
    return {factor_type: descriptors(fields.values())
            for factor_type, fields in factor_fields(module).items()}


def emit_process(module, factor_types):
    """The `types` of `mapping['Process']`, each class declaring `fields` and `factor_types`, and
    the `Process_factor_map` beside it, the same declarations read the other way round: every factor
    type a key, one no process drives an empty menu rather than a missing key."""
    declared = declaring(module, 'factor_types')
    factor_map = {factor_type: [] for factor_type in factor_types}
    for name, cls in declared:
        for factor_type in cls.__dict__['factor_types']:
            factor_map[factor_type].append(name)
    return {name: descriptors(cls.__dict__['fields']) for name, cls in declared}, factor_map


def emit_interpolation(module):
    """The `Interpolation_factor_map` beside the Factor store: the methods each routed factor type
    declares (`interpolation_methods`), the setting `construct_factor` reads for it out of the
    `Price Factor Interpolation` section - no key of a block, and offered to no other type, which
    would drop it."""
    return {factor_type: list(methods)
            for factor_type, methods in declarations(vars(module), 'interpolation_methods').items()}


def emit_calculation(module):
    """The `types` of `mapping['Calculation']` - each calculation TYPE holding its own, keyed by
    its class name, the `Object` a job document writes."""
    return {name: descriptors(cls.__dict__['fields']) for name, cls in declaring(module)}


def emit_market_prices(module):
    """The `types` of `mapping['MarketPrices']` - each price family of `module.FAMILIES` holding its
    own, keyed by the `Market Prices` type string the engine selects work by, declared as
    `market_factor_type`: the block carries a `Prices` suffix and the class a `Parameters` one, so
    neither name recovers the other."""
    return {cls.market_factor_type: descriptors(cls.fields) for cls in module.FAMILIES}


def emit_configuration(module, interpolation_default):
    """`mapping['Configuration']`, one declaration per market-data section a book states its
    bootstrap in. A `Bootstrapper Configuration` entry, keyed by the family it writes, takes
    `Prices`, the stem of the `Market Prices` type it routes on, and every scalar the family
    declares, its tables and containers being its blocks'. `Price Factor Interpolation` names the
    menu beside it, both `ModelParams` halves (`entry`, one method per routed type, and `rules`, one
    per factor, keyed by `key`), what a routed factor is built with where the section names
    neither, and the sentence a screen setting one factor's rule says (`description`).
    """
    entries = {}
    for cls in module.FAMILIES:
        stem = cls.market_factor_type[:-len('Prices')]
        dials = {PRICES_KEY: F(PRICES_KEY, 'Text', default=stem,
                               description='The Market Prices stem this entry routes on'
                               ).descriptor()}
        dials.update(descriptors(f for f in cls.fields if f.type not in ('Table', 'Container')))
        entries[cls.__name__] = {'fields': dials}
    return {'Bootstrapper Configuration': {'types': entries},
            'Price Factor Interpolation': {'entry': 'modeldefaults', 'rules': 'modelfilters',
                                           'key': 'id', 'menu': 'Interpolation_factor_map',
                                           'value': interpolation_default,
                                           'description': (
                                               'The scheme this factor alone is built under, '
                                               "ahead of its type's; a blank one clears the rule, "
                                               "so the type's applies again")}}


def emit_calibration(module):
    """The `types` of `mapping['Calibration']`: each calibration class's tuning block, keyed by the
    process it states it calibrates (`model_type`), what a `Calibrations` entry is filed under, its
    `Method` stamped from the class name, the class `construct_calibration_config` dispatches on."""
    return {cls.__dict__['model_type']: dict(
        {'Method': F('Method', 'Text', default=name,
                     description='The calibration class to run for this model').descriptor()},
        **descriptors(cls.__dict__['fields']))
        for name, cls in declaring(module, 'model_type')}


def emit_structures(base):
    """The `types` of `mapping['Structure']`: each subclass of `base`, a sales structure, under the
    name `structures.structure_named` dispatches on, with its `vernacular`, `fields` and `recipe`,
    then either the `legs` it is dealt as or its `variations`, each with the side its client buys,
    the parameters only it takes and its legs; a leg names a declared `Instrument` type.

    A selector (the field object in `base.SELECTORS`, never its key) is published with no `value`,
    choosing a variation rather than filling a leg: `required` where some variation's own parameters
    do not tell it from another's, `optional` where naming the level is enough.
    """
    entries = {}
    for cls in base.__subclasses__():
        variations = cls.__dict__.get('variations')
        own = [{f.name for f in variation.fields} for variation in (variations or {}).values()]
        needed = any(one <= other for index, one in enumerate(own)
                     for other in own[index + 1:] + own[:index])
        fields = {}
        for f in cls.__dict__['fields']:
            published = f.descriptor()
            if f in base.SELECTORS:
                published = dict({k: v for k, v in published.items() if k != 'value'},
                                 selector='required' if needed else 'optional')
            fields[f.name] = published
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
    return {cls.__name__: descriptors(cls.fields) for cls in base.__subclasses__()}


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
        elif declared[key].type == 'DateList' and isinstance(content, dict) and '.DateList' in content:
            content = utils.DateList(
                {pd.Timestamp(d['.Timestamp'] if isinstance(d, dict) else d): float(v)
                 for d, v in content['.DateList']})
        block[key] = content
    return block


def without_clocks(patch):
    """A market values patch less its clocks (`VALUE_CLOCKS`, `MARKET_QUOTE_CLOCKS`) - what
    `values_hash` is taken of, a market's identity being its numbers and not when they were read."""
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
    return [declared_block(table.parts, row) for row in rows]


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
    """Every clock wire-form `market` data carries, in the form it holds them - a price factor's
    value-bound `Date` and each quote row's stamp - what a reader asks how old a board is: the
    clocks `without_clocks` takes out of the market's identity."""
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


# ---------------------------------------------------------------------------------------
# The wire-form document tree: the verbs that read and edit a JOB DOCUMENT as it sits on
# disk, before any of it becomes an engine object.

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
        return not is_set(node) and kind != 'StructuredDeal'
    return any(not ignored(node) and live(node) for node in children)


def leaf_deals(node):
    """The deals a constructed deal-tree node prices - itself, or its children's if a container."""
    return [leaf['Instrument'] for leaf in leaves([node])]


def deal_class(name):
    """The deal type an `Object` names, or None where it names none - a name the deal module
    holds that is no deal among them."""
    cls = getattr(instruments, str(name), None)
    return cls if isinstance(cls, type) and issubclass(cls, instruments.Deal) else None


def completed(block):
    """A wire instrument tree that answers a read by name the way a constructed deal does, legs
    included: a block stating only its terms completed through the one seam a `default=` reaches a
    deal by. Completion answers a read, so the block still holds exactly the keys it was authored
    with."""
    node = DealFields(block, deal_class(block['Object']))
    if block.get('Children'):
        node['Children'] = [completed(child) for child in block['Children']]
    return node


def splice_deal(document, deal, parent_reference=None):
    """Append `deal` to a wire-form job document in place, under the root or the one container whose
    `Reference` is `parent_reference`, and return its `deal_path`; an unknown, ambiguous or
    non-container parent refuses by name. A container gains an empty `Children`, and the legs a
    composed deal carries under its own `Children` are lifted onto its node, where the engine walks.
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


def instrument_of(node):
    """The canonical TERMS of a booked node - the deal block with its legs written back under it.
    One reading, used by the booking, the amendment and the compile alike, so an amended container
    is an amendment of the instrument that was booked rather than of a different spelling of it."""
    deal = dict(node['Instrument']['.Deal'])
    if node.get('Children'):
        deal['Children'] = node['Children']
    return deal


def update_market_quote(document, name, block):
    """Install or update one `Market Prices` block in a wire-form job document, in place.

    An update is VALUE-ONLY, for every family at once: everything except each quote row's
    `Quoted_Market_Value`, `Quoted_Bid`/`Quoted_Ask` and `Timestamp` must stand, because the pillar
    set, the expiries, the strikes, the conventions and the tolerances are STRUCTURE - a plan and a
    pinned grid hang off them, so a moved node is a re-authoring, never a tick. A two-way is
    value-side for the reason the mid is. The two blocks are compared on the split `plan_hash` and
    `market_patch` take (`partition_market_price`). Returns 'installed' or 'updated'.
    """
    if not isinstance(block, dict) or 'instrument' not in block:
        raise ValueError('{}: a Market Prices block is {{"instrument": {{...}}}}'.format(name))
    prices = explicit(document).setdefault('Market Prices', {})
    if name in prices:
        plans = [partition_market_price(held)[0]['instrument'] for held in (prices[name], block)]
        if plans[0] != plans[1]:
            raise ValueError('{}: structure differs from the installed block - a moved node is a '
                             'new plan; re-author it deliberately'.format(name))
        prices[name] = block
        return 'updated'
    prices[name] = block
    return 'installed'


def sniff_indent(text):
    """A JSON file's own indent, two where it shows none, so a rewrite is a diff of the change and
    nothing else."""
    found = re.search(r'\n( +)"', text)
    return len(found.group(1)) if found else 2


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

#: Each table a market-price family declares, by its key, and its columns.
_quote_tables = [(f.name, parts_of(f)) for cls in bootstrappers.FAMILIES for f in cls.fields]
#: The tables whose rows travel the value plane: those whose row DECLARES every
#: `MARKET_QUOTE_VALUES` key, whatever the table is called, so a family carrying only a mid stays
#: plan-side and one growing the block joins by declaring it (`partition_market_price` reads it).
MARKET_QUOTE_CONTAINERS = tuple(sorted({key for key, row in _quote_tables
                                        if set(MARKET_QUOTE_VALUES) <= {c.name for c in row}}))
#: Which of those keys says WHEN a row was read rather than what it says: the one declared a `Date`.
MARKET_QUOTE_CLOCKS = tuple(sorted({c.name for _, row in _quote_tables for c in row
                                    if c.name in MARKET_QUOTE_VALUES and c.type == 'Date'}))

#: The registries the store and the partition read, each off its declarations - read at call time
#: through this module, never bound by name at import, as the families import from here. A deal
#: type's are its declaring class's own (`deal_types`).
OBSERVES = declarations(deal_types(instruments), 'observes')
#: Each type's `Exposure` components, a tuple of one where it declares one.
EXPOSURES = {kind: (terms,) if isinstance(terms, Exposure) else terms
             for kind, terms in declarations(deal_types(instruments), 'exposure').items()}
FACTOR_FIELDS = factor_fields(riskfactors)
_types, _sections, _containers, _vernacular, _titles = emit_instrument(instruments)
_factor_types = emit_factor(riskfactors)
#: Every factor type's value-bound `Date` fields, the clocks that travel with its numbers
#: (`Quote_Timestamp` on a surface), keyed by EVERY factor type so a name it does not know is a
#: market price (`without_clocks`).
VALUE_CLOCKS = {type_name: tuple(sorted(key for key, f in declared.items()
                                        if f.bind == 'value' and f.type == 'Date'))
                for type_name, declared in FACTOR_FIELDS.items()}
_process_types, _process_factor_map = emit_process(stochasticprocess, _factor_types)

#: The blank value of a table COLUMN, keyed by the `obj` token it is published under. A shape is
#: never a column, so a blank curve or surface is its type's `blank` instead.
default = {kind.token or name: kind.cell for name, kind in TYPES.items() if kind.cell is not None}

#: The `System Parameters` a job states, which `Config` reads.
SYSTEM = [F('Base_Currency', 'Text', default='USD',
            description='The currency every exchange rate in the market data is quoted against; '
                        'each calculation reports in its own '
                        '`Currency`'), F('Base_Date', 'Date', default='',
                                                       description='The day the market data is '
                                                                   'dated: bootstrappers solve '
                                                                   'their quotes on it and SIMM '
                                                                   'values on it; other runs value '
                                                                   'at their own `Base_Date`'),
          F('Exclude_Deals_With_Missing_Market_Data', 'Text', default='Yes', values=['Yes', 'No'],
            description='Yes drops a deal its market data cannot price from the run, No keeps it '
                        'in, marked at zero'),
          F('Correlations_Healing_Method', 'Text', default='Eigenvalue_Raising',
            values=['Eigenvalue_Raising', 'Alternating_Projections'],
            description='How a correlation matrix that is not positive definite is repaired: by '
                        'raising its negative eigenvalues, or by alternating projections')]

#: Every JSON store a front end renders from. Only the create-deal menu is hand-written; the rest
#: is emitted from the declarations.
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
    structures.Structure.POLICY.name: {'fields': descriptors(structures.Structure.POLICY.fields)},
    # the UI's two menus, the same declarations read the other way round
    'Process_factor_map': _process_factor_map,
    'Interpolation_factor_map': emit_interpolation(riskfactors),
    # its one "type" is a UI panel, and `System Parameters` is consumed by `Config`
    'System': {'fields': descriptors(SYSTEM), 'types': {'Config': [f.name for f in SYSTEM]}},
    'Instrument': {
        # the create-deal menu, the one hand-kept part of the store; whether a type holds children
        # is `Deal.accepts_children`, emitted as `containers` below
        'groups': {
            'New Structure': ['NettingCollateralSet', 'StructuredDeal', 'StructuredDealBreakClause',
                              'PriceSwapDeal'],
            'New Interest Rate Derivative':
                ['FixedCashflowDeal', 'CFFixedListDeal', 'CFFixedInterestListDeal',
                 'CFFloatingInterestListDeal', 'DepositDeal', 'CapDeal', 'FRADeal',
                 'FloorDeal', 'SwapInterestDeal', 'SwaptionDeal',
                 'YieldInflationCashflowListDeal', 'CashAccountDeal'],
            'New FX Derivative':
                ['FXNonDeliverableForward', 'FXForwardDeal', 'FXOptionDeal', 'FXEuropeanOption',
                 'FXBinaryOption',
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
