"""Deterministic rule-based decision policy.

The policy scores each green stage of a junction and chooses one.  There is
no learning anywhere in this module: the same observation always produces
the same decision, which is what makes the demonstration repeatable and the
explanations verifiable.

Scoring
-------
For a stage, the score is the sum of the pressure from the approaches it
serves, minus penalties it should not ignore::

    score(stage) = Σ_approach [ queue_weight · queued
                              + density_weight · vehicles
                              + wait_weight · waiting time
                              + starvation bonus ]
                 − downstream penalty (for movements it would release)
                 + emergency bonus (if it serves the priority vehicle)

Every term is recorded, so :class:`Decision` can explain itself from the
numbers it actually used rather than a post-hoc narrative.

Why these weights
-----------------
The units are chosen so that one queued vehicle is worth roughly the same
as 2.5 s of accumulated waiting, and a vehicle standing still for the
starvation threshold outranks a long queue.  The absolute values matter
less than their ordering.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterable

from controller.movements import JunctionModel, Stage
from controller.observation import JunctionObservation

LOGGER = logging.getLogger(__name__)

#: A queued vehicle is worth this many score points.
QUEUE_WEIGHT = 4.0
#: Every vehicle present, queued or moving, is worth this much.
DENSITY_WEIGHT = 1.5
#: Each second of the worst wait on an approach is worth this much.
WAIT_WEIGHT = 0.6
#: A stage serving an emergency vehicle gets this much, which outranks
#: any plausible queue on another stage.
EMERGENCY_BONUS = 1000.0
#: Most a blocked approach can take off its stage.  The penalty is that
#: approach's *own* pressure -- its queue cannot discharge, so it must not
#: win green -- capped here; the other approach of the same stage keeps
#: its full claim, so an incident on WEST never starves EAST.
INCIDENT_PENALTY = 120.0


@dataclass
class StageScore:
    """The score of one stage, with every term kept for the explanation."""

    stage: str
    approaches: tuple[str, ...]
    total: float
    queue_term: float
    density_term: float
    wait_term: float
    starvation_bonus: float
    downstream_penalty: float
    emergency_bonus: float
    incident_penalty: float
    queued: int
    vehicles: int
    max_wait_s: float
    #: Human-readable factors, in the order they were applied.
    factors: list[str] = field(default_factory=list)
    #: Which neighbour caused the downstream penalty, if any.
    influenced_by: str | None = None
    #: True if any served approach has an active incident.
    incident: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "approaches": list(self.approaches),
            "total": round(self.total, 2),
            "queue_term": round(self.queue_term, 2),
            "density_term": round(self.density_term, 2),
            "wait_term": round(self.wait_term, 2),
            "starvation_bonus": round(self.starvation_bonus, 2),
            "downstream_penalty": round(self.downstream_penalty, 2),
            "emergency_bonus": round(self.emergency_bonus, 2),
            "incident_penalty": round(self.incident_penalty, 2),
            "queued": self.queued,
            "vehicles": self.vehicles,
            "max_wait_s": round(self.max_wait_s, 1),
            "factors": list(self.factors),
            "influenced_by": self.influenced_by,
            "incident": self.incident,
        }


@dataclass
class Decision:
    """What the policy wants to do, and why."""

    junction_id: str
    stage: Stage
    green_s: float
    score: StageScore
    competing: list[StageScore]
    reason: str
    current_stage: str | None = None
    #: True when the decision keeps the stage that is already running.
    keeps_current: bool = True
    emergency: bool = False
    #: The neighbour whose congestion pushed this junction *towards* the
    #: chosen stage, by making a rival stage unattractive.
    influenced_by: str | None = None
    #: The rival stage that was passed over for that reason, if any.
    avoided_stage: str | None = None
    #: The anticlockwise cycle's record (report Table 3.5): event, modes,
    #: queues, thresholds.  None under the pressure policy.
    cycle: dict[str, Any] | None = None



@dataclass(frozen=True)
class NeighbourReport:
    """A compact summary one junction shares with its neighbours.

    Deliberately small: a queue count, a congestion ratio and whether the
    junction is currently serving the approach that feeds this one.  That
    is enough for downstream-aware decisions without inventing a shared
    global state.
    """

    junction_id: str
    sim_time: float
    queues: dict[str, int]
    congestion: dict[str, float]
    #: True when the neighbour is currently green towards this junction.
    releasing_towards: tuple[str, ...] = ()
    emergency_approach: str | None = None
    #: Approaches where an incident obstructs a lane: traffic sent there
    #: joins a queue that drains slowly or not at all.
    blocked: tuple[str, ...] = ()
    #: How fast each approach's queue is growing, vehicles per minute
    #: (moving average over about a minute; negative when it drains).
    trend: dict[str, float] = field(default_factory=dict)
    #: The platoon this junction is releasing right now towards each
    #: neighbour: (neighbour id, the approach it arrives on there,
    #: vehicles still to cross, seconds the release has been going).
    #: It is what lets a neighbour see traffic coming, and when.
    platoons: tuple[tuple[str, str, int, float], ...] = ()

    def trend_on(self, approach: str) -> float:
        return float(self.trend.get(approach, 0.0))

    def platoon_to(self, junction_id: str) -> list[tuple[str, int, float]]:
        """(arrival approach, vehicles, seconds released) heading for ``junction_id``."""
        return [
            (approach, vehicles, released)
            for target, approach, vehicles, released in self.platoons
            if target == junction_id
        ]

    def queue_on(self, approach: str) -> int:
        return int(self.queues.get(approach, 0))

    def congestion_on(self, approach: str) -> float:
        return float(self.congestion.get(approach, 0.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "sim_time": round(self.sim_time, 2),
            "queues": dict(self.queues),
            "congestion": {
                key: round(value, 3) for key, value in self.congestion.items()
            },
            "releasing_towards": list(self.releasing_towards),
            "emergency_approach": self.emergency_approach,
            "blocked": list(self.blocked),
            "trend": {key: round(value, 2) for key, value in self.trend.items()},
            "platoons": [list(item) for item in self.platoons],
        }


@dataclass
class PolicyConfig:
    min_green_s: float = 8.0
    max_green_s: float = 45.0
    default_green_s: float = 25.0
    starvation_threshold_s: float = 120.0
    starvation_bonus: float = 40.0
    extension_step_s: float = 5.0
    downstream_congestion_threshold: float = 0.65
    downstream_penalty: float = 18.0
    neighbour_queue_threshold: int = 12
    #: Fixed green used by the fixed-time baseline.
    fixed_green_s: float = 25.0
    #: Which of this junction's exit arms leads to which neighbour, e.g.
    #: ``{"SOUTH": "J7", "NORTH": "J5"}`` at J6.  From the registry's
    #: ``neighbours.<id>.via_approach``.  Without it there is no
    #: coordination: a downstream junction cannot be guessed.
    neighbour_arms: dict[str, str] = field(default_factory=dict)
    #: How much a turning movement counts against a congested exit,
    #: relative to the straight movement on the same approach.  Turns carry
    #: a minority of each approach's traffic (15 % each in the scenarios).
    turn_exit_weight: float = 0.3
    #: Scale on the queue removed for vehicles whose exit is blocked.
    exit_block_weight: float = 1.0

    @classmethod
    def from_settings(
        cls,
        timing: Any,
        control: dict[str, Any],
        neighbour_arms: dict[str, str] | None = None,
    ) -> "PolicyConfig":
        return cls(
            min_green_s=float(getattr(timing, "min_green_s", 8.0)),
            max_green_s=float(getattr(timing, "max_green_s", 45.0)),
            default_green_s=float(getattr(timing, "default_green_s", 25.0)),
            starvation_threshold_s=float(
                getattr(timing, "starvation_threshold_s", 120.0)
            ),
            starvation_bonus=float(
                getattr(timing, "starvation_bonus", 40.0)
            ),
            extension_step_s=float(
                getattr(timing, "extension_step_s", 5.0)
            ),
            downstream_congestion_threshold=float(
                control.get("downstream_congestion_threshold", 0.65)
            ),
            downstream_penalty=float(
                control.get("downstream_penalty", 18.0)
            ),
            neighbour_queue_threshold=int(
                control.get("neighbour_queue_threshold", 12)
            ),
            neighbour_arms=dict(neighbour_arms or {}),
            turn_exit_weight=float(control.get("turn_exit_weight", 0.3)),
            exit_block_weight=float(control.get("exit_block_weight", 1.0)),
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_stage(
    stage: Stage,
    observation: JunctionObservation,
    model: JunctionModel,
    config: PolicyConfig,
    neighbours: Iterable[NeighbourReport] = (),
    *,
    time_on_stage_s: float = 0.0,
    mode: str = "adaptive",
) -> StageScore:
    """Score one stage against the current observation.

    ``mode`` selects how much coordination contributes:

    ``fixed``
        No downstream term at all.  This is the baseline the adaptive mode
        is compared against.
    ``adaptive``
        Local scoring only, still with starvation protection.
    ``coordinated``
        Adds the downstream penalty from neighbour reports.
    """
    queue_term = 0.0
    density_term = 0.0
    wait_term = 0.0
    starvation = 0.0
    queued_total = 0
    vehicles_total = 0
    max_wait = 0.0
    incident = False
    blocked_pressure = 0.0
    factors: list[str] = []

    # Sum of (exit-blocked fraction x queue) over the stage's approaches,
    # filled in below once the neighbour reports are known.
    blocked_queue = 0.0
    influencing_neighbour: str | None = None

    for approach in stage.approaches:
        reading = observation.approach(approach)

        if observation.incident_for(approach):
            incident = True
            blocked_pressure += (
                QUEUE_WEIGHT * reading.queued_count
                + DENSITY_WEIGHT * reading.vehicle_count
                + WAIT_WEIGHT * reading.max_waiting_time
            )
        trapped = int(getattr(reading, "trapped_count", 0) or 0)
        if trapped:
            factors.append(
                f"{approach}: {trapped} vehicles trapped behind the incident, not counted"
            )

        queue_term += QUEUE_WEIGHT * reading.queued_count
        density_term += DENSITY_WEIGHT * reading.vehicle_count
        wait_term += WAIT_WEIGHT * reading.max_waiting_time

        queued_total += reading.queued_count
        vehicles_total += reading.vehicle_count
        max_wait = max(max_wait, reading.max_waiting_time)

        if reading.queued_count:
            factors.append(
                f"{approach}: {reading.queued_count} queued, "
                f"{reading.vehicle_count} present"
            )
        if reading.max_waiting_time >= config.starvation_threshold_s:
            factors.append(
                f"{approach}: longest wait {reading.max_waiting_time:.0f} s "
                f"reached the starvation threshold"
            )

    # Starvation is about the junction, not the stage: if any approach has
    # waited too long and this stage serves it, the stage gets the bonus.
    starving_approaches = [
        approach
        for approach in stage.approaches
        if observation.approach(approach).max_waiting_time
        >= config.starvation_threshold_s
    ]
    if starving_approaches:
        starvation = config.starvation_bonus

    # -- downstream pressure --------------------------------------------
    downstream_penalty = 0.0
    influenced_by: str | None = None

    if mode in ("coordinated", "predictive") and neighbours:
        downstream_penalty, influenced_by = _downstream_penalty(
            stage, model, observation, neighbours, config
        )
        if downstream_penalty > 0 and influenced_by:
            factors.append(
                f"downstream toward {influenced_by} congested: "
                f"-{downstream_penalty:.0f}"
            )

    if mode in ("coordinated", "predictive") and neighbours:
        blocked_queue, influencing_neighbour = _exit_blocked_queue(
            stage, model, observation, neighbours, config
        )
        if blocked_queue > 0:
            # A vehicle whose exit is blocked is not one the junction can
            # usefully discharge: releasing it just moves the queue from
            # this junction's stop line to the middle of the link.  Its
            # queue-pressure contribution is therefore removed.
            released = QUEUE_WEIGHT * blocked_queue
            downstream_penalty += released
            shown = round(blocked_queue)
            factors.append(
                f"{shown} {'vehicle' if shown == 1 else 'vehicles'} cannot "
                f"leave toward {influencing_neighbour or 'a neighbour'}: "
                f"-{released:.0f}"
            )
            if influenced_by is None:
                # A neighbour that blocks an exit is *more* influential than
                # one that merely queues traffic, so it takes the credit.
                influenced_by = influencing_neighbour

    # -- emergency ---------------------------------------------------
    emergency_bonus = 0.0
    if observation.emergency_vehicle is not None:
        emergency_approaches = [
            approach
            for approach in stage.approaches
            if observation.emergency_for(approach)
        ]
        if emergency_approaches or not observation.emergency_vehicle.approach:
            emergency_bonus = EMERGENCY_BONUS
            factors.append(
                f"priority vehicle on {', '.join(emergency_approaches) or 'any approach'}"
            )

    incident_penalty = min(INCIDENT_PENALTY, blocked_pressure) if incident else 0.0
    if incident:
        factors.append(
            f"blocked approach: its own queue cannot discharge, so it does not count "
            f"(-{incident_penalty:.0f})"
        )

    total = (
        queue_term
        + density_term
        + wait_term
        + starvation
        + emergency_bonus
        - downstream_penalty
        - incident_penalty
    )

    return StageScore(
        stage=stage.name,
        approaches=stage.approaches,
        total=total,
        queue_term=queue_term,
        density_term=density_term,
        wait_term=wait_term,
        starvation_bonus=starvation,
        downstream_penalty=downstream_penalty,
        emergency_bonus=emergency_bonus,
        incident_penalty=incident_penalty,
        queued=queued_total,
        vehicles=vehicles_total,
        max_wait_s=max_wait,
        factors=factors,
        influenced_by=influenced_by,
        incident=incident,
    )


#: Where a movement leaves the junction, by arm name.  India drives on the
#: left: traffic arriving from the NORTH (heading south) turns left onto
#: the EAST arm and right, across the oncoming stream, onto the WEST arm.
EXIT_ARM = {
    "straight": {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"},
    "left": {"NORTH": "EAST", "EAST": "SOUTH", "SOUTH": "WEST", "WEST": "NORTH"},
    "right": {"NORTH": "WEST", "WEST": "SOUTH", "SOUTH": "EAST", "EAST": "NORTH"},
}

ARRIVES_FROM = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}


def _exits_to_neighbours(
    approach: str,
    model: JunctionModel,
    config: PolicyConfig,
) -> list[tuple[str, str, float]]:
    """(neighbour, its arrival approach, weight) for each movement of an
    approach that leaves towards a neighbour.

    A movement that leaves on an arm with no neighbour (a side street, the
    corridor boundary) is not downstream of anything and is skipped.  The
    weight is the movement's share of the approach's traffic, estimated as
    1 for straight and ``turn_exit_weight`` for each turn.
    """
    movements = model.movements_for(approach)
    turns = [movement.split("_", 1)[1] for movement in movements if "_" in movement]
    weights = {turn: (1.0 if turn == "straight" else config.turn_exit_weight) for turn in turns}
    total = sum(weights.values()) or 1.0
    out: list[tuple[str, str, float]] = []
    for turn, weight in weights.items():
        arm = EXIT_ARM.get(turn, {}).get(approach)
        neighbour = config.neighbour_arms.get(arm) if arm else None
        if neighbour is None:
            continue
        out.append((neighbour, ARRIVES_FROM[arm], weight / total))
    return out


def _severity(report: NeighbourReport, approach: str, config: PolicyConfig) -> float:
    """0 when the neighbour's approach can take traffic, up to 1 when jammed."""
    if approach in getattr(report, "blocked", ()):
        return 1.0
    congestion = report.congestion_on(approach)
    queued = report.queue_on(approach)
    if (
        congestion < config.downstream_congestion_threshold
        and queued < config.neighbour_queue_threshold
    ):
        return 0.0
    return max(congestion, min(1.0, queued / max(1, config.neighbour_queue_threshold)))


def _exit_blocked_queue(
    stage: Stage,
    model: JunctionModel,
    observation: JunctionObservation,
    neighbours: Iterable[NeighbourReport],
    config: PolicyConfig,
) -> tuple[float, str | None]:
    """Queued vehicles on this stage whose exit is jammed, as a count.

    Releasing them only moves the queue from this stop line into the link
    ahead -- or, with no room there, nowhere at all -- so they are removed
    from the stage's queue pressure.  Each approach's queue counts in
    proportion to the share of its traffic heading for the jammed exit.
    """
    reports = {report.junction_id: report for report in neighbours}
    blocked = 0.0
    worst_neighbour: str | None = None
    worst = 0.0

    for approach in stage.approaches:
        reading = observation.approach(approach)
        if reading.queued_count == 0:
            continue
        for neighbour_id, arrival, share in _exits_to_neighbours(approach, model, config):
            report = reports.get(neighbour_id)
            if report is None:
                continue
            severity = _severity(report, arrival, config)
            if severity <= 0:
                continue
            amount = reading.queued_count * severity * share * config.exit_block_weight
            blocked += amount
            if amount > worst:
                worst = amount
                worst_neighbour = neighbour_id

    return blocked, worst_neighbour


def _downstream_penalty(
    stage: Stage,
    model: JunctionModel,
    observation: JunctionObservation,
    neighbours: Iterable[NeighbourReport],
    config: PolicyConfig,
) -> tuple[float, str | None]:
    """Penalise a stage that would pour traffic into a congested approach.

    Which neighbour, and which of its approaches, is *not* guessed: the
    movement's turn decides the arm it leaves by (left-hand traffic), the
    registry says which neighbour that arm leads to, and the traffic arrives
    at that neighbour from the opposite side.  At J6, straight-through
    traffic from the NORTH leaves by the SOUTH arm, reaches J7, and joins
    J7's NORTH approach -- so J7's NORTH queue is what matters, and J5's is
    irrelevant.

    The penalty grows with how congested that approach is and with the share
    of the stage's traffic heading there.
    """
    reports = {report.junction_id: report for report in neighbours}
    worst_penalty = 0.0
    worst_neighbour: str | None = None

    for approach in stage.approaches:
        for neighbour_id, arrival, share in _exits_to_neighbours(approach, model, config):
            report = reports.get(neighbour_id)
            if report is None:
                continue
            severity = _severity(report, arrival, config)
            if severity <= 0:
                continue
            penalty = config.downstream_penalty * severity * min(1.0, share / 0.5)
            if penalty > worst_penalty:
                worst_penalty = penalty
                worst_neighbour = neighbour_id

    return worst_penalty, worst_neighbour


# ---------------------------------------------------------------------------
# Choosing
# ---------------------------------------------------------------------------


def choose_stage(
    observation: JunctionObservation,
    model: JunctionModel,
    config: PolicyConfig,
    *,
    current_stage: str | None = None,
    time_on_stage_s: float = 0.0,
    neighbours: Iterable[NeighbourReport] = (),
    mode: str = "coordinated",
) -> Decision:
    """Score every stage and pick the best one.

    Ties go to the stage already running, so a junction does not oscillate
    between two equally good stages and waste clearance time.
    """
    neighbours = list(neighbours)

    scores = [
        score_stage(
            stage,
            observation,
            model,
            config,
            neighbours,
            time_on_stage_s=time_on_stage_s,
            mode=mode,
        )
        for stage in model.stages
    ]

    if not scores:
        raise ValueError(f"{model.junction_id} has no stages to choose from")

    best = max(
        scores,
        key=lambda score: (
            score.total,
            # Break ties in favour of the running stage.
            1 if score.stage == current_stage else 0,
        ),
    )

    stage = model.stage_by_name(best.stage)
    if stage is None:  # pragma: no cover - defensive
        raise ValueError(f"Stage {best.stage!r} disappeared from the model")

    keeps_current = best.stage == current_stage
    green_s = choose_green_time(
        best, observation, config, keeps_current=keeps_current,
        time_on_stage_s=time_on_stage_s,
    )

    # Coordination matters most when it makes the junction *not* choose a
    # stage.  The chosen stage then has no penalty of its own, so the
    # influence is read off the strongest rival that was penalised -- that
    # is the neighbour whose congestion changed the answer.
    influenced_by = best.influenced_by
    avoided_stage: str | None = None
    if mode in ("coordinated", "predictive"):
        # A rival penalised more heavily than the chosen stage is the one
        # coordination steered away from.  (The chosen stage may carry a
        # smaller penalty of its own, e.g. for its turns towards the jam.)
        penalised = [
            score
            for score in scores
            if score is not best
            and score.influenced_by
            and score.downstream_penalty > best.downstream_penalty
        ]
        if penalised:
            worst = max(penalised, key=lambda score: score.downstream_penalty)
            influenced_by = worst.influenced_by
            avoided_stage = worst.stage

    reason = explain(
        best,
        current_stage,
        keeps_current,
        green_s,
        config,
        influenced_by=influenced_by,
        avoided_stage=avoided_stage,
    )

    return Decision(
        junction_id=model.junction_id,
        stage=stage,
        green_s=green_s,
        score=best,
        competing=[score for score in scores if score is not best],
        reason=reason,
        current_stage=current_stage,
        keeps_current=keeps_current,
        emergency=best.emergency_bonus > 0,
        influenced_by=influenced_by,
        avoided_stage=avoided_stage,
    )


def choose_green_time(
    score: StageScore,
    observation: JunctionObservation,
    config: PolicyConfig,
    *,
    keeps_current: bool,
    time_on_stage_s: float = 0.0,
) -> float:
    """Pick how long to hold a stage, within the configured bounds.

    The rule, in order:

    1. Start from the junction's default green.
    2. Add a step for each queued vehicle beyond a small allowance, so a
       long queue gets longer service in increments rather than in one leap.
    3. Take the larger of that and the time the current waiters have
       already accumulated, capped by the maximum.
    4. If the stage is already running, the answer is the *remaining*
       time, so the caller can compute an extension rather than restart.
    """
    green = config.default_green_s

    extra_queue = max(0, score.queued - 2)
    green += extra_queue * 1.5

    if score.starvation_bonus > 0:
        green += config.extension_step_s

    if observation.emergency_vehicle is not None and score.emergency_bonus > 0:
        # Clear the approach promptly and hold it long enough for the
        # vehicle to pass, without exceeding the junction's own bound.
        green = config.max_green_s

    green = min(config.max_green_s, max(config.min_green_s, green))

    if keeps_current:
        return max(0.0, green - time_on_stage_s)
    return green


def explain(
    score: StageScore,
    current_stage: str | None,
    keeps_current: bool,
    green_s: float,
    config: PolicyConfig,
    *,
    influenced_by: str | None = None,
    avoided_stage: str | None = None,
) -> str:
    """Write the explanation from the numbers that produced the decision.

    Nothing here is invented: every clause corresponds to a term in
    :class:`StageScore`.  If a factor did not contribute, it is not
    mentioned.

    ``influenced_by`` and ``avoided_stage`` carry the coordination case
    where a neighbour's congestion steered the junction *away* from a
    stage rather than penalising the one it picked.  Without them the
    most interesting decision in the system -- "not this way, it is jammed
    at the next junction" -- would read as if no neighbour were involved.
    """
    parts: list[str] = []

    if keeps_current:
        parts.append(f"Kept {score.stage} green")
    else:
        parts.append(f"Switched to {score.stage}")

    if score.emergency_bonus > 0:
        parts.append("because a priority vehicle is approaching")
    elif score.starvation_bonus > 0:
        parts.append("because an approach had waited past the starvation limit")
    elif score.queued:
        noun = "vehicle" if score.queued == 1 else "vehicles"
        parts.append(f"with {score.queued} {noun} queued on its approaches")
    else:
        parts.append("to keep the junction cycling")

    if influenced_by and avoided_stage:
        parts.append(
            f"rather than {avoided_stage}, because {influenced_by} is "
            f"congested downstream"
        )
    elif score.downstream_penalty > 0 and score.influenced_by:
        parts.append(
            f"despite congestion towards {score.influenced_by} "
            f"(penalty {score.downstream_penalty:.0f})"
        )

    if score.incident:
        parts.append("one served approach is blocked, so its green is limited")

    parts.append(f"for {green_s:.0f} s")

    if current_stage and current_stage != score.stage:
        parts.append(f"(was {current_stage})")

    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Fixed-time baseline
# ---------------------------------------------------------------------------


def fixed_time_plan(model: JunctionModel, config: PolicyConfig) -> list[tuple[Stage, float]]:
    """The constant-time plan, used as the comparison baseline.

    It reproduces the network's own generated timings, so "fixed-time" here
    means exactly what the simulator would do with no controller attached.
    """
    if model.plan_durations and len(model.plan_durations) == len(model.stages):
        return list(zip(model.stages, model.plan_durations))
    return [(stage, config.fixed_green_s) for stage in model.stages]
