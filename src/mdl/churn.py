"""The synthetic world: entities, attributes, and a clock that supersedes facts.

Two attribute lifetimes, on purpose. Permanent attributes never change, so a
policy that forgets aggressively will eventually lose them as well; ephemeral
attributes change on a schedule, so a policy that never forgets will keep the
wrong one. The interesting decay rate is the one that trades those two failures
against each other, and it cannot exist without both.
"""

from __future__ import annotations

import numpy as np

from .facts import EPHEMERAL, PERMANENT, Fact, build_fact

ATTRIBUTES = {
    "address": EPHEMERAL,
    "phone": EPHEMERAL,
    "plan": EPHEMERAL,
    "employer": EPHEMERAL,
    "birth_date": PERMANENT,
    "blood_group": PERMANENT,
}

CHURN_DAYS = {"slow": 180.0, "medium": 30.0, "fast": 7.0}
FIRST_NAMES = ("Amina", "Bashir", "Chen", "Dilip", "Elena", "Farid", "Grace", "Hasan",
               "Iris", "Jamal", "Kavya", "Liam", "Mina", "Nadia", "Omar", "Priya")
LAST_NAMES = ("Ahmed", "Bose", "Castillo", "Das", "Egan", "Ferdous", "Gomez", "Hossain",
              "Ibrahim", "Jain", "Khan", "Lopez", "Mia", "Nair", "Okafor", "Park")
STREETS = ("Main", "Lake", "Station", "Park", "River", "Market", "Hill", "Garden")
PLANS = ("basic", "standard", "premium", "business")
GROUPS = ("A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-")


def _value(rng: np.random.Generator, attribute: str, entity_index: int) -> str:
    if attribute == "address":
        return f"flat {rng.integers(1, 200)} {STREETS[rng.integers(len(STREETS))]} road"
    if attribute == "phone":
        return f"01{rng.integers(300000000, 999999999)}"
    if attribute == "plan":
        return f"{PLANS[rng.integers(len(PLANS))]} plan"
    if attribute == "employer":
        return f"company {int(rng.integers(1, 40))}"
    if attribute == "birth_date":
        return f"19{int(rng.integers(60, 99))}-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 28)):02d}"
    if attribute == "blood_group":
        return GROUPS[rng.integers(len(GROUPS))]
    raise KeyError(attribute)


def entity_names(n: int, rng: np.random.Generator, interference: bool) -> list[str]:
    """Distinct names, plus deliberate near-duplicates when interference is on.

    Two people whose names differ by one letter give retrieval an ambiguity that
    decay cannot resolve: both facts are equally fresh, so recency has nothing to
    say and eviction has everything. Names are drawn without replacement so that
    the only near-duplicates in the store are the intended ones.
    """
    combos = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    if n > len(combos):
        raise ValueError(f"cannot draw {n} distinct names from {len(combos)} combinations")
    picked = [combos[i] for i in rng.choice(len(combos), size=n, replace=False)]
    if not interference:
        return picked
    names = list(picked)
    for i in range(1, n, 2):
        base = names[i - 1]
        vowel = "o" if base[-1] != "o" else "a"
        candidate = base[:-1] + vowel
        names[i] = candidate if candidate not in names else f"{base[:-1]}u"
    return names


class World:
    """A store of facts over a simulated clock, with supersession."""

    def __init__(self, n_entities: int = 50, churn: str = "medium", interference: bool = False,
                 horizon_days: float = 720.0, seed: int = 0):
        if churn not in CHURN_DAYS:
            raise ValueError(f"churn must be one of {sorted(CHURN_DAYS)}")
        self.rng = np.random.default_rng(seed)
        self.churn = churn
        self.churn_days = CHURN_DAYS[churn]
        self.horizon_days = horizon_days
        self.interference = interference
        self.n_entities = n_entities
        self.names = entity_names(n_entities, self.rng, interference)
        self.facts: list[Fact] = []
        self._current: dict[tuple[int, str], int] = {}

    # -- writing -----------------------------------------------------------
    def _append(self, fact: Fact) -> None:
        self.facts.append(fact)
        self._current[(fact.entity_id, fact.attribute)] = fact.fact_id

    def write(self, fact: Fact) -> None:
        key = (fact.entity_id, fact.attribute)
        previous = self._current.get(key)
        if previous is not None:
            old = self.facts[previous]
            self.facts[previous] = Fact(**{**old.__dict__,
                                           "t_valid_to": fact.t_valid_from,
                                           "superseded_by": fact.fact_id})
        self._append(fact)

    def build(self) -> "World":
        t = 0.0
        for entity_id, name in enumerate(self.names):
            for attribute, lifetime in ATTRIBUTES.items():
                self.write(build_fact(
                    fact_id=len(self.facts), entity_id=entity_id, entity_name=name,
                    attribute=attribute, value=_value(self.rng, attribute, entity_id),
                    t_created=t, t_valid_from=t, t_valid_to=None, lifetime=lifetime,
                    tags=("interference",) if self.interference and entity_id % 2 else (),
                ))
        return self

    def churn_to(self, t_end: float) -> "World":
        """Advance the clock, superseding ephemeral attributes on a schedule.

        The rate is one change per entity per ``churn_days``, so the population's
        event rate scales with its size. Getting this wrong is the difference
        between a world with a few stale facts and one where staleness is the
        normal case.
        """
        t = max((f.t_created for f in self.facts), default=0.0)
        rate = self.churn_days / max(1, self.n_entities)
        while t < t_end:
            t += float(self.rng.exponential(rate))
            if t >= t_end:
                break
            entity_id = int(self.rng.integers(self.n_entities))
            ephemeral = [a for a, life in ATTRIBUTES.items() if life == EPHEMERAL]
            attribute = ephemeral[int(self.rng.integers(len(ephemeral)))]
            self.write(build_fact(
                fact_id=len(self.facts), entity_id=entity_id, entity_name=self.names[entity_id],
                attribute=attribute, value=_value(self.rng, attribute, entity_id),
                t_created=t, t_valid_from=t, t_valid_to=None, lifetime=EPHEMERAL,
                tags=("interference",) if self.interference and entity_id % 2 else (),
            ))
        return self

    # -- reading -----------------------------------------------------------
    def current(self, entity_id: int, attribute: str) -> Fact | None:
        fid = self._current.get((entity_id, attribute))
        return None if fid is None else self.facts[fid]

    def valid_at(self, t_now: float) -> list[Fact]:
        return [f for f in self.facts if f.valid_at(t_now)]

    def stale_at(self, t_now: float) -> list[Fact]:
        return [f for f in self.facts if not f.valid_at(t_now)]

    def truth_at(self, t_now: float, entity_id: int, attribute: str) -> Fact | None:
        """The fact valid at ``t_now``, which is the ground truth for a query."""
        best = None
        for fact in self.facts:
            if fact.entity_id != entity_id or fact.attribute != attribute:
                continue
            if fact.valid_at(t_now) and (best is None or fact.t_valid_from > best.t_valid_from):
                best = fact
        return best
