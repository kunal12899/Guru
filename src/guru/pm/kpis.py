"""KPI definitions (configs/kpis.toml) and how one KPI gets its value.

A KPI is a number with an opinion: a direction (higher or lower is better), an
optional target, an owner whose work moves it, and a reason it exists. Its value
comes from the run's observations, a flat dict like

    {"eval.candidate.accuracy": 0.62, "eval.baseline.accuracy": 0.81, ...}

either directly (`source`) or by a fixed formula over two keys (`formula` +
`inputs`). Formulas are a closed set ("diff", "ratio"), never eval()'d strings,
so a config typo fails loudly instead of running code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from guru import config

DIRECTIONS = {"higher", "lower"}
UNITS = {"rate", "score", "ratio", "usd", "tokens", "count"}
FORMULAS = {"diff", "ratio"}
TARGET_STATUSES = {"proposed", "approved"}


@dataclass
class Objective:
    id: str
    name: str
    why: str = ""


@dataclass
class KPI:
    id: str
    objective: str
    name: str
    direction: str
    unit: str
    owner: str
    why: str
    stage: str = ""
    priority: int = 1
    needs: str = ""
    source: str | None = None
    formula: str | None = None
    inputs: list[str] = field(default_factory=list)
    target: float | None = None
    target_status: str | None = None
    target_after_baseline: bool = False
    baseline: float | None = None       # only when pinned in config
    tolerance: float = 0.01

    # ---- the KPI's opinion about numbers

    def better(self, a: float, b: float) -> bool:
        """Is `a` better than `b` by more than the noise tolerance?"""
        return (a - b > self.tolerance) if self.direction == "higher" else (b - a > self.tolerance)

    def meets(self, v: float) -> bool:
        if self.target is None:
            return False
        return v >= self.target if self.direction == "higher" else v <= self.target

    def gap(self, v: float) -> float:
        """Normalized distance to target, 0 when met, so gaps compare across units.

        rate  -> absolute points (0.62 vs 0.80 is 0.18)
        score -> points / 100    (chrF 31 vs 40 is 0.09)
        other -> relative, capped at 1 (cost ratio 0.5 vs 0.2 is 1.0)
        """
        if self.target is None or self.meets(v):
            return 0.0
        d = abs(v - self.target)
        if self.unit == "rate":
            return round(d, 4)
        if self.unit == "score":
            return round(d / 100, 4)
        return round(min(1.0, d / max(abs(self.target), 1e-9)), 4)

    def value(self, obs: dict[str, float]) -> float | None:
        if self.source:
            v = obs.get(self.source)
            return None if v is None else float(v)
        a, b = (obs.get(k) for k in self.inputs)
        if a is None or b is None:
            return None
        if self.formula == "diff":
            return round(float(a) - float(b), 4)
        if not b:                         # ratio with a zero/None denominator
            return None
        return round(float(a) / float(b), 4)

    def keys(self) -> list[str]:
        return [self.source] if self.source else list(self.inputs)


@dataclass
class KPIConfig:
    objectives: dict[str, Objective]
    kpis: dict[str, KPI]
    defaults: dict

    def for_objective(self, oid: str) -> list[KPI]:
        return [k for k in self.kpis.values() if k.objective == oid]

    def used_keys(self) -> set[str]:
        return {key for k in self.kpis.values() for key in k.keys()}


class KPIConfigError(ValueError):
    pass


def parse(raw: dict) -> KPIConfig:
    defaults = {"tolerance": 0.01, "stall_runs": 3, "tighten_after_met_runs": 3,
                **raw.get("defaults", {})}
    objectives = {o["id"]: Objective(o["id"], o["name"], o.get("why", ""))
                  for o in raw.get("objectives", [])}
    kpis: dict[str, KPI] = {}
    errors = []
    for d in raw.get("kpis", []):
        d = {"tolerance": defaults["tolerance"], **d}
        kid = d.get("id", "?")
        try:
            k = KPI(**d)
        except TypeError as e:            # unknown or missing field
            errors.append(f"{kid}: {e}")
            continue
        if kid in kpis:
            errors.append(f"{kid}: duplicate id")
        if k.objective not in objectives:
            errors.append(f"{kid}: unknown objective {k.objective!r}")
        if k.direction not in DIRECTIONS:
            errors.append(f"{kid}: direction must be one of {sorted(DIRECTIONS)}")
        if k.unit not in UNITS:
            errors.append(f"{kid}: unit must be one of {sorted(UNITS)}")
        if bool(k.source) == bool(k.formula):
            errors.append(f"{kid}: give exactly one of `source` or `formula`")
        if k.formula and (k.formula not in FORMULAS or len(k.inputs) != 2):
            errors.append(f"{kid}: formula must be one of {sorted(FORMULAS)} with 2 inputs")
        if k.target is not None and k.target_status not in TARGET_STATUSES:
            errors.append(f"{kid}: a target needs target_status 'proposed' or 'approved'")
        if not 1 <= k.priority <= 3:
            errors.append(f"{kid}: priority must be 1..3")
        kpis[kid] = k
    if errors:
        raise KPIConfigError("configs/kpis.toml:\n  " + "\n  ".join(errors))
    return KPIConfig(objectives, kpis, defaults)


def load(name: str = "kpis") -> KPIConfig:
    return parse(config.load(name))
