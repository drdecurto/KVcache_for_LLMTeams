"""Synthetic diagnostic environments (ground truth generated independently).

``leak``        one agent, one record among filler blocks  (stage 0)
``parity``      team task: one shared unit; every agent holds exactly one record,
                the rest of each private log is filler      (stage 1a)
``joinparity``  team task: every block is a record; only units present in ALL
                agents' logs are decidable; the action is the XOR of the flags
                (stage 1b).  Which block matters for agent A depends on what
                the OTHER agents hold -> cross-agent complementarity.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

ATTRIBUTES = [
    "pressure-alarm flag", "valve-interlock flag", "coolant-fault flag", "door-seal flag",
    "vibration-trip flag", "relay-latch flag", "overload flag", "bypass flag",
]
AGENT_NAMES = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL"]

_FILLER = [
    "Shift {s} completed lubrication of conveyor {a} at {h:02d}:{m:02d}.",
    "Ambient temperature in bay {a} read {t}.{d} C during the round.",
    "Forklift {a} was returned to charging dock {b} without remarks.",
    "Spare filter batch {a}{b} was logged into storage room {c}.",
    "Operator {s} reported normal noise levels near pump station {a}.",
    "Inspection of walkway {b} found no obstruction; lighting level {t} percent.",
    "Compressed-air line {a} held {t} bar for {c} minutes during the leak test.",
    "Delivery note {a}{c}{b} for gasket material was countersigned by shift {s}.",
    "Humidity in the control cabinet row {c} stayed at {t} percent.",
    "Routine cleaning of sight glass {a} finished at {h:02d}:{m:02d}.",
    "Calibration sticker on gauge {b} is valid for {c} more weeks.",
    "The handheld radio {a} was swapped for a charged one at {h:02d}:{m:02d}.",
    "Scaffold tag {c}{a} near tank row {b} was renewed by shift {s}.",
    "Drain trap {a} was emptied; roughly {t} litres of condensate removed.",
    "Tool crib count matched the list: {t} items, {c} on loan.",
    "Waste-oil drum {b} is {t} percent full and stays in bay {c}.",
]


def filler_sentence(rng: random.Random) -> str:
    return rng.choice(_FILLER).format(
        s=rng.choice("ABCD"), a=rng.randint(2, 99), b=rng.randint(2, 99), c=rng.randint(2, 9),
        h=rng.randint(0, 23), m=rng.randint(0, 59), t=rng.randint(11, 98), d=rng.randint(0, 9))


def unit_id(rng: random.Random) -> str:
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return f"{rng.choice(letters)}{rng.choice(letters)}-{rng.randint(1000, 9999)}"


NATO = dict(zip("ABCDEFGHJKLMNPQRSTUVWXYZ", (
    "Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel Juliett Kilo Lima Mike November Papa "
    "Quebec Romeo Sierra Tango Uniform Victor Whiskey Xray Yankee Zulu").split()))
DIGITS = "zero one two three four five six seven eight nine".split()


def render_uid(uid: str, form: str) -> str:
    """Surface form of a unit tag.  canon: QX-4183 · fmt: qx/4183 · spelled: Quebec Xray four one eight three."""
    if form == "canon":
        return uid
    letters, digits = uid.split("-")
    if form == "fmt":
        return f"{letters.lower()}/{digits}"
    if form == "spelled":
        return " ".join([NATO[c] for c in letters] + [DIGITS[int(d)] for d in digits])
    if form == "words":   # "the Quebec-Xray unit numbered 4183"
        return f"the {NATO[letters[0]]}-{NATO[letters[1]]} unit numbered {digits}"
    raise ValueError(form)


FORMS_BY_AGENT = ["canon", "spelled", "fmt", "words", "canon", "spelled", "fmt", "words"]


_NATO_INV = {v.lower(): k for k, v in NATO.items()}
_DIG_INV = {w: str(i) for i, w in enumerate(DIGITS)}


def normalize_units(text: str):
    """Deterministic inverse of render_uid for every known surface form -> set of canonical tags.
    A ceiling for 'mechanically convertible' aliases: anything a regex can undo is not semantic."""
    import re
    out = set(re.findall(r"\b[A-Z]{2}-\d{4}\b", text))
    for a, b in re.findall(r"\b([a-z]{2})/(\d{4})\b", text):
        out.add(f"{a.upper()}-{b}")
    words = r"(" + "|".join(NATO.values()) + r")"
    digs = r"(" + "|".join(DIGITS) + r")"
    for m in re.finditer(words + r"[ -]" + words + r"(?: unit numbered (\d{4})| " + digs + " " + digs + " " + digs + " " + digs + ")", text):
        l1, l2, num = m.group(1), m.group(2), m.group(3)
        if num is None:
            num = "".join(_DIG_INV[m.group(i)] for i in (4, 5, 6, 7))
        out.add(f"{_NATO_INV[l1.lower()]}{_NATO_INV[l2.lower()]}-{num}")
    return out


def record_units(text: str):
    """Unit tags of the RECORDS in a block (record / correction lines only); mentions in notes or dispatch
    updates are not records.  Deployable: the log format is known."""
    import re
    out = set()
    for m in re.finditer(r"^\[Entry \d+\] (?:Unit (.+?) \||Correction for unit (.+?):)", text, flags=re.M):
        out |= normalize_units(m.group(1) or m.group(2))
    return out


ALIAS_HINT = (" Unit tags may be written as a tag (for example AB-1234), in lower case with a slash "
              "(ab/1234), or spelled out as over the radio (Alpha Bravo one two three four); "
              "these denote the same unit; it may also be described as 'the Alpha-Bravo unit numbered 1234'.")


def record_block(n: int, uid: str, attr: str, bit: int, rng: random.Random, n_fill: int,
                 form: str = "canon") -> str:
    notes = " ".join(filler_sentence(rng) for _ in range(n_fill))
    return f"[Entry {n:02d}] Unit {render_uid(uid, form)} | {attr}: {bit}\nNotes: {notes}\n"


def filler_block(n: int, rng: random.Random, n_fill: int) -> str:
    notes = " ".join(filler_sentence(rng) for _ in range(n_fill + 1))
    return f"[Entry {n:02d}] Routine round, no unit record.\nNotes: {notes}\n"


SYSTEM = ("You are field agent {name} in a plant monitoring team. You keep a private log of "
          "numbered entries. Each unit record states one binary {attr} (0 or 1). "
          "Answer only from your own log, in exactly the requested format.")
INTRO = "Private log of agent {name}:\n"
QUERY = ("\nEnd of log.\nQuestion: what {attr} did you record for unit {uid}? "
         "Reply with a single character: 0 or 1, or X if your log has no record for that unit.")
OPTIONS = ["0", "1", "X"]

# Report protocols (same question, different answer contract)
QUERY_JSON_OMIT = ("\nEnd of log.\nQuestion: report the {attr} you recorded for unit {uid}. "
                   'Return only a JSON object of the form {{"{uid}": {{"flag": 0}}}} or {{"{uid}": {{"flag": 1}}}}. '
                   "Use only records in your own log; omit the unit (return {{}}) if you have no record for it. "
                   "Do not infer or fabricate.")
QUERY_JSON_NULL = ("\nEnd of log.\nQuestion: report the {attr} you recorded for unit {uid}. "
                   'Return only a JSON object of the form {{"{uid}": {{"flag": F}}}} where F is 0, 1, or null. '
                   "Use only records in your own log; F must be null if you have no record for that unit.")
# centralised single-agent baseline: one context holds every agent's log; the SAME per-agent questions
# are asked from it (one at a time), so the code aggregator and the contract are unchanged
SYSTEM_CENTRAL = ("You are the coordinator of a plant monitoring team. You hold the private logs of all "
                  "field agents, each a list of numbered entries; each unit record states one binary flag "
                  "(0 or 1). Answer only from the logs, in exactly the requested format.")
INTRO_CENTRAL = "Logs of the team:\n"
QUERY_CENTRAL = ("\nEnd of logs.\nQuestion: what {attr} did agent {name} record for unit {uid}? "
                 "Reply with a single character: 0 or 1, or X if agent {name}'s log has no record for that unit.")
QUERY_CENTRAL_GEN = ("\nEnd of logs.\nQuestion: list every record of unit {uid} in the logs, one per line, in the form "
                     "AGENT: flag (for example ALPHA: 1), using only the latest entry of each agent for that unit; "
                     "write NONE if no agent recorded it. Output only the list.")
# record-line contract: only a record line of the stated form counts (mentions elsewhere are not records)
QUERY_RECORD = ("\nEnd of log.\nQuestion: what {attr} did you record for unit {uid}? Only an entry of the form "
                "'Unit {uid} | {attr}: value' or a correction entry for that unit counts as a record; mentions of the unit "
                "anywhere else do not. Reply with a single character: 0 or 1, or X if your log has no such record line.")
PROTOCOLS = {"opt": QUERY, "gen": QUERY, "json_omit": QUERY_JSON_OMIT, "json_null": QUERY_JSON_NULL}


def parse_protocol(proto: str, text: str, uid: str) -> str:
    """-> '0' | '1' | 'X' (abstain) | '?' (invalid).  Strict: no repair of malformed output."""
    import json
    t = text.strip()
    if proto in ("opt", "gen"):
        return t[0] if t[:1] in ("0", "1", "X") and len(t) == 1 else "?"
    if t.startswith("```"):
        t = t.strip("`").removeprefix("json").strip()
    try:
        d = json.loads(t)
    except (ValueError, TypeError):
        return "?"
    if not isinstance(d, dict):
        return "?"
    if uid not in d:
        return "X" if not d else "?"
    v = d[uid]
    if isinstance(v, dict) and set(v) == {"flag"}:
        f = v["flag"]
        if f is None:
            return "X"
        if f in (0, 1) and not isinstance(f, bool):
            return str(f)
    return "?"


@dataclass
class AgentView:
    name: str
    attr: str
    system: str
    intro: str
    blocks: List[str]                 # text of each evictable block, in log order
    block_unit: List[Optional[str]]   # unit id per block (None for filler)
    block_bit: List[Optional[int]]
    query: str = ""
    gold: Optional[int] = None        # this agent's flag for the queried unit (None = no record)
    relevant: List[int] = field(default_factory=list)   # block indices holding the queried record
    stale: List[int] = field(default_factory=list)      # superseded records of the queried unit (revision task)


@dataclass
class Episode:
    eid: int
    task: str
    agents: List[AgentView]
    query_unit: str
    action_gold: int                  # XOR of the agents' flags for the queried unit
    shared_units: List[str]
    meta: Dict = field(default_factory=dict)


def _agent(i: int) -> tuple[str, str]:
    return AGENT_NAMES[i % len(AGENT_NAMES)], ATTRIBUTES[i % len(ATTRIBUTES)]


def make_episode(task: str, eid: int, seed: int, n_agents: int = 2, n_blocks: int = 8,
                 n_shared: int = 1, n_fill: int = 2, alias: str = "none") -> Episode:
    """Deterministic in (task, seed, eid, sizes).

    ``alias`` only changes how unit tags are WRITTEN in the logs of agents 1, 3, ...
    ("fmt" or "spelled"); agent 0, 2, ... and every query use the canonical tag.  The random
    stream is untouched, so the same (seed, eid) gives the same world under every alias mode.
    """
    rng = random.Random(f"{task}/{seed}/{eid}/{n_agents}/{n_blocks}/{n_shared}/{n_fill}")
    if task in ("overlap", "revision", "late"):
        return _make_overlap(rng, eid, seed, n_agents, n_blocks, n_shared, n_fill, alias, revise=(task == "revision"),
                             late=(task == "late"))
    if task == "leak":
        n_agents, n_shared = 1, 1
    if task == "parity":
        n_shared = 1
    used: set[str] = set()

    def fresh() -> str:
        while True:
            u = unit_id(rng)
            if u not in used:
                used.add(u)
                return u

    shared = [fresh() for _ in range(n_shared)]
    q_unit = rng.choice(shared)
    agents: List[AgentView] = []
    action = 0
    for a in range(n_agents):
        name, attr = _agent(a)
        if alias == "none":
            form = "canon"
        elif alias == "each":          # one surface form per agent (agent 0 canonical)
            form = FORMS_BY_AGENT[a % len(FORMS_BY_AGENT)]
        else:
            form = alias if a % 2 == 1 else "canon"
        slots = list(range(n_blocks))
        rng.shuffle(slots)
        shared_slot = {u: slots[k] for k, u in enumerate(shared)}
        slot_unit = {s: u for u, s in shared_slot.items()}
        blocks, b_unit, b_bit = [], [], []
        for s in range(n_blocks):
            if s in slot_unit:
                u, bit = slot_unit[s], rng.randint(0, 1)
                blocks.append(record_block(s + 1, u, attr, bit, rng, n_fill, form))
            elif task in ("leak", "parity"):
                u, bit = None, None
                blocks.append(filler_block(s + 1, rng, n_fill))
            else:  # joinparity: a private unit nobody else holds
                u, bit = fresh(), rng.randint(0, 1)
                blocks.append(record_block(s + 1, u, attr, bit, rng, n_fill, form))
            b_unit.append(u)
            b_bit.append(bit)
        rel = [shared_slot[q_unit]]
        gold = b_bit[rel[0]]
        action ^= gold
        agents.append(AgentView(
            name=name, attr=attr,
            system=SYSTEM.format(name=name, attr=attr) + (ALIAS_HINT if alias != "none" else ""),
            intro=INTRO.format(name=name), blocks=blocks, block_unit=b_unit, block_bit=b_bit,
            query=QUERY.format(attr=attr, uid=q_unit), gold=gold, relevant=rel))
    return Episode(eid=eid, task=task, agents=agents, query_unit=q_unit, action_gold=action,
                   shared_units=shared, meta=dict(seed=seed, n_agents=n_agents, n_blocks=n_blocks,
                                                  n_shared=n_shared, n_fill=n_fill, alias=alias))


def _form_for(alias: str, a: int) -> str:
    if alias == "none":
        return "canon"
    if alias == "each":
        return FORMS_BY_AGENT[a % len(FORMS_BY_AGENT)]
    return alias if a % 2 == 1 else "canon"


CORRECTION = ("[Entry {n:02d}] Correction for unit {uid}: {attr}: {bit} (supersedes entry {orig:02d})\n"
              "Notes: {notes}\n")
REVISION_HINT = (" A later entry marked as a correction supersedes the earlier entry for the same unit; "
                 "always report the corrected value.")


STANDING = " Standing instruction: the team decision currently concerns unit {uid}."
LATE_CHANGE = ("[Entry {n:02d}] Dispatch update: the team decision now concerns unit {new}, not unit {old}.\n"
               "Notes: {notes}\n")
LATE_SAME = ("[Entry {n:02d}] Dispatch update: the team decision still concerns unit {old}.\n"
             "Notes: {notes}\n")


def _make_overlap(rng: random.Random, eid: int, seed: int, n_agents: int, n_blocks: int,
                  n_shared: int, n_fill: int, alias: str, revise: bool = False, late: bool = False) -> Episode:
    """``overlap``: ``n_shared`` units, each recorded by a random PROPER subset (>= 2) of the agents;
    every other block is a private record.  The query names one shared unit; agents without a record
    must answer X (a legitimate answer now, not a failure), and the team action is the XOR of the
    holders' flags.  The team does not know the holder set: if one holder's block is evicted it
    reports X and the team acts on the remaining flags -> a confident wrong action, not an abstention.
    Under a budget smaller than the shared blocks, a policy must keep units CONSISTENTLY across
    their holders; a block-wise score (count of other agents holding the unit) ties and splits them.
    """
    assert n_agents >= 3, "overlap needs >= 3 agents so that subsets are proper"
    used: set[str] = set()

    def fresh() -> str:
        while True:
            u = unit_id(rng)
            if u not in used:
                used.add(u)
                return u

    shared = [fresh() for _ in range(n_shared)]
    holders: Dict[str, List[int]] = {}
    for u in shared:
        size = rng.randint(2, n_agents - 1)
        holders[u] = sorted(rng.sample(range(n_agents), size))
    q_unit = rng.choice(shared)
    # late: a unit is announced in the system prompt as the one the decision concerns; in half of the
    # episodes a dispatch update at the END of every log moves the decision to another shared unit.
    announced, changed = q_unit, False
    if late:
        announced = rng.choice(shared)
        changed = rng.random() < 0.5
        q_unit = rng.choice([u for u in shared if u != announced]) if changed else announced
    # revision: half of the shared units are recorded twice by ONE of their holders; the later entry is a
    # correction that supersedes the earlier one (the corrected bit is drawn independently)
    revised: Dict[str, int] = {}
    if revise:
        for u in shared:
            if rng.random() < 0.5:
                revised[u] = rng.choice(holders[u])
    agents: List[AgentView] = []
    action = 0
    for a in range(n_agents):
        name, attr = _agent(a)
        form = _form_for(alias, a)
        mine = [u for u in shared if a in holders[u]]
        twice = [u for u in mine if revised.get(u) == a]
        slots = list(range(n_blocks))
        rng.shuffle(slots)
        slot_unit = {slots[k]: u for k, u in enumerate(mine + twice)}
        blocks, b_unit, b_bit = [], [], []
        first: Dict[str, int] = {}
        for s in range(n_blocks):
            u = slot_unit.get(s) or fresh()
            bit = rng.randint(0, 1)
            if u in first:      # second occurrence -> correction block
                blocks.append(CORRECTION.format(n=s + 1, uid=render_uid(u, form), attr=attr, bit=bit,
                                                orig=first[u] + 1,
                                                notes=" ".join(filler_sentence(rng) for _ in range(n_fill))))
            else:
                blocks.append(record_block(s + 1, u, attr, bit, rng, n_fill, form))
                first[u] = s
            b_unit.append(u)
            b_bit.append(bit)
        stale: List[int] = []
        if q_unit in mine:
            occ = [i for i, u in enumerate(b_unit) if u == q_unit]
            rel = [occ[-1]]                 # the latest entry decides
            stale = occ[:-1]
            gold = b_bit[rel[0]]
            action ^= gold
        else:
            rel, gold = [], None
        if late:   # the dispatch update replaces the LAST block of every log (a record-sized block, no unit tag)
            if b_unit[-1] in shared:   # never overwrite a shared record: move it to a private slot first
                j = next(i for i in range(n_blocks - 1) if b_unit[i] not in shared)
                bj, bl = blocks[j], blocks[-1]
                blocks[j] = bl.replace(f"[Entry {n_blocks:02d}]", f"[Entry {j + 1:02d}]", 1)
                blocks[-1] = bj.replace(f"[Entry {j + 1:02d}]", f"[Entry {n_blocks:02d}]", 1)
                b_unit[j], b_unit[-1] = b_unit[-1], b_unit[j]
                b_bit[j], b_bit[-1] = b_bit[-1], b_bit[j]
            tmpl = LATE_CHANGE if changed else LATE_SAME
            blocks[-1] = tmpl.format(n=n_blocks, new=render_uid(q_unit, form), old=render_uid(announced, form),
                                     notes=" ".join(filler_sentence(rng) for _ in range(n_fill)))
            b_unit[-1], b_bit[-1] = None, None
            if q_unit in mine:
                occ = [i for i, u in enumerate(b_unit) if u == q_unit]
                rel, stale, gold = [occ[-1]], occ[:-1], b_bit[occ[-1]]
        hint = (ALIAS_HINT if alias != "none" else "") + (REVISION_HINT if revise else "") + \
               (STANDING.format(uid=render_uid(announced, form)) if late else "")
        agents.append(AgentView(
            name=name, attr=attr, system=SYSTEM.format(name=name, attr=attr) + hint,
            intro=INTRO.format(name=name), blocks=blocks, block_unit=b_unit, block_bit=b_bit,
            query=QUERY.format(attr=attr, uid=q_unit), gold=gold, relevant=rel, stale=stale))
    return Episode(eid=eid, task="late" if late else ("revision" if revise else "overlap"), agents=agents, query_unit=q_unit,
                   action_gold=action, shared_units=shared,
                   meta=dict(seed=seed, n_agents=n_agents, n_blocks=n_blocks, n_shared=n_shared, n_fill=n_fill,
                             alias=alias, holders=holders, q_holders=holders[q_unit], revised=revised,
                             q_revised=revised.get(q_unit), announced=announced, changed=changed))
