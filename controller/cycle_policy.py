"""The report's controller: an anticlockwise cycle with bounded priority.

Section 3.6 of the project report specifies it, and this module follows it
term for term.  Each junction cycles its four approaches one at a time,
North -> West -> South -> East (anticlockwise on the map), in one of two
modes:

``NORMAL``    the cycle: each approach gets the normal green ``G_norm``.
``PRIORITY``  a bounded green ``G_prio`` for an approach whose queue
              outgrew the rest; afterwards the cycle resumes at the
              approach after it.

For every competing approach *d* the agent computes a cooperative score
that discounts traffic the downstream junction cannot take::

    S(d) = q(d) - lambda_spill * max(0, q_down(d) - theta_down)

where ``q(d)`` is the stationary queue (speed < 0.5 m/s; vehicles trapped
behind an incident are excluded because no green can serve them) and
``q_down(d)`` is the queue on the neighbour's approach that receives *d*'s
straight-through traffic.  Then:

* **Priority interrupt** (mid-green):
  ``alpha >= G_min  and  max S >= theta  and  max S >= q(current) + delta``.
* **Cycle boundary** (``alpha >= G_norm``): if the best ``S >= theta`` it
  gets a bounded priority green, otherwise the cycle advances.
* **Priority completion** (``alpha >= G_prio``): held while its own queue
  is still ``>= theta`` and the highest score, up to ``G_max``; then the
  cycle resumes at the next approach.

Three additions to the report's rules:

* an approach with no vehicles is skipped when its turn comes.  Ending a
  green early once its approach has emptied (``gap_out``) is optional and
  off by default: it raised mean waits in tests;
* an approach whose first vehicle has waited ``starvation_s`` is served
  next whatever the scores (a guarantee the score rule alone cannot give);
* an emergency vehicle gets its approach after ``G_min`` and keeps it, up
  to ``G_max``, while it is there.

Predictive coordination (mode ``predictive``)
---------------------------------------------
Three fixed rules that act on what the *neighbours* report, before the
congestion arrives rather than after:

* **Early green.**  A neighbour reports the platoon it is releasing towards
  this junction and which approach it will arrive on.  If it will arrive
  within ``predict_horizon_s``, a red approach's score includes it, so its
  priority green can start before the platoon reaches the stop line.
* **Hold for the platoon.**  If the running green's approach has a platoon
  of at least ``platoon_hold_min`` vehicles due within
  ``platoon_hold_window_s``, the green is held (once, never past G_max)
  until the platoon has passed instead of stopping it.
* **Spillback forecast.**  A neighbour's receiving queue is projected
  ``predict_horizon_s`` ahead from its reported growth rate, and the
  downstream discount uses the forecast: release slows *before* the link
  fills.

Everything is deterministic: the same observations give the same decisions,
and every decision records the exact numbers it was taken on (the fields of
the report's Table 3.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from controller.decision_policy import (
    Decision,
    NeighbourReport,
    PolicyConfig,
    StageScore,
    _exits_to_neighbours,
)
from controller.movements import ANTICLOCKWISE, JunctionModel
from controller.observation import JunctionObservation

NORMAL = "NORMAL"
PRIORITY = "PRIORITY"

# Event names, as in the report's Table 3.5 and Table 5.4.
CYCLE_START = "CYCLE_START"
PLATOON_HOLD = "PLATOON_HOLD"
NORMAL_CYCLE_COMPLETED = "NORMAL_CYCLE_COMPLETED"
PRIORITY_INTERRUPT = "PRIORITY_INTERRUPT"
PRIORITY_GRANTED_AT_CYCLE_BOUNDARY = "PRIORITY_GRANTED_AT_CYCLE_BOUNDARY"
PRIORITY_HOLD = "PRIORITY_HOLD"
PRIORITY_COMPLETED = "PRIORITY_COMPLETED"
EMERGENCY_PREEMPTION = "EMERGENCY_PREEMPTION"
STARVATION_GUARD = "STARVATION_GUARD"


@dataclass
class CycleConfig:
    """Table 3.4 of the report.

    The report gives the greens in simulation steps of 0.1 s (G_norm 500,
    G_min 100, G_max 750, G_prio 250); they are seconds here.
    """

    g_norm_s: float = 50.0
    g_min_s: float = 10.0
    g_max_s: float = 75.0
    g_prio_s: float = 25.0
    theta: int = 8
    delta: int = 5
    theta_down: int = 12
    lambda_spill: float = 1.0
    hold_step_s: float = 5.0
    starvation_s: float = 150.0
    skip_empty: bool = True
    gap_out: bool = False
    #: End a priority green after g_min once its queue has discharged (the
    #: report's Table 5.4 shows a 15 s priority green), rather than always
    #: running g_prio.
    end_priority_on_discharge: bool = False
    fixed_green_s: float = 25.0
    #: Predictive coordination (mode "predictive").
    predict_horizon_s: float = 30.0
    #: Start an early green when the platoon's front is this close: about
    #: the yellow + all-red (5 s) plus a few seconds to get moving.
    early_green_lead_s: float = 10.0
    platoon_hold_min: int = 5
    platoon_hold_window_s: float = 15.0
    #: Each predictive rule can be switched off on its own.
    rule_early_green: bool = True
    rule_platoon_hold: bool = True
    rule_spillback_forecast: bool = True
    #: May a predicted platoon *interrupt* the running green (true), or
    #: only decide which approach goes next at the changeover (false)?
    early_green_interrupts: bool = True
    yellow_s: float = 3.0
    all_red_s: float = 2.0
    order: tuple[str, ...] = ANTICLOCKWISE

    @classmethod
    def from_settings(cls, control: dict[str, Any]) -> "CycleConfig":
        raw = dict(control.get("cycle") or {})
        defaults = cls()
        values: dict[str, Any] = {}
        for name in (
            "g_norm_s", "g_min_s", "g_max_s", "g_prio_s", "lambda_spill",
            "hold_step_s", "starvation_s", "fixed_green_s", "yellow_s", "all_red_s",
            "predict_horizon_s", "platoon_hold_window_s", "early_green_lead_s",
        ):
            values[name] = float(raw.get(name, getattr(defaults, name)))
        for name in ("theta", "delta", "theta_down", "platoon_hold_min"):
            values[name] = int(raw.get(name, getattr(defaults, name)))
        for name in ("skip_empty", "gap_out", "end_priority_on_discharge",
                     "rule_early_green", "rule_platoon_hold", "rule_spillback_forecast",
                     "early_green_interrupts"):
            values[name] = bool(raw.get(name, getattr(defaults, name)))
        order = raw.get("order")
        if order:
            values["order"] = tuple(str(item).upper() for item in order)
        return cls(**values)


@dataclass
class ApproachScore:
    direction: str
    queue: int
    vehicles: int
    max_wait_s: float
    downstream_queue: int = 0
    downstream_junction: str | None = None
    downstream_approach: str | None = None
    penalty: float = 0.0
    trapped: int = 0
    emergency: bool = False
    #: An incident is reported on this approach.
    blocked: bool = False
    #: Vehicles behind the incident included in ``queue`` (they can
    #: squeeze past through an open lane).
    trapped_counted: int = 0
    #: The neighbour's receiving approach is obstructed by an incident.
    downstream_blocked: bool = False
    #: Predictive mode: a platoon a neighbour is sending here.
    incoming: int = 0
    incoming_from: str | None = None
    incoming_eta_s: float | None = None
    #: The part of ``incoming`` added to the score (red approaches only).
    predicted_add: int = 0
    #: Predictive mode: the downstream queue forecast and its growth rate.
    downstream_forecast: float | None = None
    downstream_trend: float = 0.0

    @property
    def score(self) -> float:
        return self.queue + self.predicted_add - self.penalty

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "queue": self.queue,
            "vehicles": self.vehicles,
            "score": round(self.score, 2),
            "downstream_queue": self.downstream_queue,
            "downstream_junction": self.downstream_junction,
            "penalty": round(self.penalty, 2),
            "max_wait_s": round(self.max_wait_s, 1),
            "trapped": self.trapped,
            "incoming": self.incoming,
            "incoming_from": self.incoming_from,
            "incoming_eta_s": None if self.incoming_eta_s is None else round(self.incoming_eta_s, 1),
            "predicted_add": self.predicted_add,
            "downstream_forecast": None if self.downstream_forecast is None else round(self.downstream_forecast, 1),
        }


@dataclass
class CycleState:
    mode: str = NORMAL
    current: str | None = None
    #: Where the normal cycle resumes after a priority green.
    resume_after: str | None = None
    #: True once the priority green has been extended (logged once).
    holding: bool = False
    emergency: bool = False
    history: list[str] = field(default_factory=list)
    #: Predictive mode: the green is held for a platoon until this green
    #: time (seconds), once per green.
    hold_until: float | None = None
    platoon_held: bool = False


class CyclePolicy:
    """One junction's NORMAL/PRIORITY state machine."""

    def __init__(
        self,
        junction_id: str,
        model: JunctionModel,
        config: CycleConfig,
        policy: PolicyConfig,
        *,
        coordinated: bool = True,
    ):
        self.junction_id = junction_id
        self.model = model
        self.config = config
        self.policy = policy
        self.coordinated = coordinated
        self.state = CycleState()
        self.order = tuple(d for d in config.order if model.stage_by_name(d) is not None)
        #: Predictive coordination on/off (mode "predictive").
        self.predictive = False
        #: Seconds for a platoon to travel from each neighbour to this
        #: junction's stop line (set by the application from the network).
        self.link_travel_s: dict[str, float] = {}

    # -- scoring ----------------------------------------------------------

    def scores(
        self, observation: JunctionObservation, neighbours: Iterable[NeighbourReport] = ()
    ) -> dict[str, ApproachScore]:
        reports = {report.junction_id: report for report in neighbours}
        emergency = observation.emergency_vehicle
        incident = getattr(observation, "incident", None)
        blocked_approach = getattr(incident, "approach", None) if incident is not None else None
        out: dict[str, ApproachScore] = {}
        for direction in self.order:
            reading = observation.approach(direction)
            trapped = int(getattr(reading, "trapped_count", 0) or 0)
            # Behind a partial blockage the vehicles can squeeze past, so
            # they are demand to serve (report Table 4.4: priority green to
            # discharge the trapped queue).  Behind a full one, no green
            # moves them, so they are not counted.
            counted = trapped if getattr(reading, "partially_blocked", False) else 0
            item = ApproachScore(
                direction=direction,
                queue=int(reading.queued_count) + counted,
                trapped_counted=counted,
                vehicles=int(reading.vehicle_count),
                max_wait_s=float(reading.max_waiting_time),
                trapped=int(getattr(reading, "trapped_count", 0) or 0),
                emergency=bool(emergency is not None and emergency.approach == direction),
                blocked=bool(incident is not None and blocked_approach in (None, direction)),
            )
            worst = 0.0
            for neighbour_id, arrival, share in _exits_to_neighbours(direction, self.model, self.policy):
                report = reports.get(neighbour_id)
                if report is None:
                    continue
                queue = report.queue_on(arrival)
                forecast = None
                trend = 0.0
                if self.predictive and self.config.rule_spillback_forecast:
                    # Rule 3: where will that queue be when our traffic arrives?
                    trend = report.trend_on(arrival)
                    forecast = queue + max(0.0, trend) * self.config.predict_horizon_s / 60.0
                weighted = (forecast if forecast is not None else queue) * min(1.0, share / 0.5)
                blocked = arrival in getattr(report, "blocked", ())
                if blocked:
                    # Do not pour traffic into a link an accident is
                    # holding up (report Table 4.4): treated as at least
                    # theta above theta_down.
                    weighted = max(weighted, float(self.config.theta_down + self.config.theta))
                if weighted >= worst:
                    worst = weighted
                    item.downstream_queue = queue
                    item.downstream_junction = neighbour_id
                    item.downstream_approach = arrival
                    item.downstream_blocked = blocked
                    item.downstream_forecast = forecast
                    item.downstream_trend = trend
                    lam = self.config.lambda_spill if self.coordinated else 0.0
                    item.penalty = lam * max(0.0, weighted - self.config.theta_down)
            out[direction] = item
        if self.predictive:
            # Rule 1: platoons the neighbours are releasing towards us.
            for report in reports.values():
                for arrival, vehicles, released in report.platoon_to(self.junction_id):
                    item = out.get(arrival)
                    if item is None or vehicles <= 0:
                        continue
                    travel = self.link_travel_s.get(report.junction_id, 25.0)
                    item.incoming += int(vehicles)
                    item.incoming_from = report.junction_id
                    # The front of the platoon left when the neighbour's
                    # green began; the vehicles still reported follow it.
                    item.incoming_eta_s = max(0.0, travel - float(released))
            for item in out.values():
                if (
                    self.config.rule_early_green
                    and item.incoming
                    and item.direction != self.state.current
                    and (item.incoming_eta_s or 0.0) <= self.config.early_green_lead_s
                ):
                    item.predicted_add = item.incoming
        return out

    def _platoon_hold(self, here: ApproachScore, alpha: float, scores: dict[str, ApproachScore]) -> Decision | None:
        """Rule 2: keep the green for a platoon that is about to arrive."""
        cfg, state = self.config, self.state
        if (
            not self.predictive
            or not cfg.rule_platoon_hold
            or state.platoon_held
            or here.incoming < cfg.platoon_hold_min
        ):
            return None
        eta = here.incoming_eta_s
        if eta is None or eta > cfg.platoon_hold_window_s:
            return None
        until = min(cfg.g_max_s, alpha + eta + min(here.incoming, 15) * 1.0)
        if until <= alpha + 1.0:
            return None
        state.platoon_held = True
        state.hold_until = until
        return self._decision(
            PLATOON_HOLD, here.direction, state.mode, scores, alpha,
            f"Green on {here.direction} held to {until:.0f} s: {here.incoming} vehicles released by "
            f"{here.incoming_from} {_arrival(eta)}, so they pass on green instead of "
            f"stopping (at most {cfg.g_max_s:.0f} s in all).",
            green_s=until, keeps=True,
        )

    # -- the cycle ----------------------------------------------------------

    def next_in_cycle(self, after: str | None, scores: dict[str, ApproachScore]) -> str | None:
        """The approach after ``after`` in the cycle, skipping empty ones."""
        if not self.order:
            return None
        start = self.order.index(after) if after in self.order else -1
        for step in range(1, len(self.order) + 1):
            direction = self.order[(start + step) % len(self.order)]
            if direction == after:
                continue
            if not self.config.skip_empty or scores[direction].vehicles > 0:
                return direction
        return None

    def decide(
        self,
        observation: JunctionObservation,
        alpha: float,
        neighbours: Iterable[NeighbourReport] = (),
        *,
        green: bool = True,
    ) -> Decision | None:
        """The decision for this step, or None to keep the current green.

        ``alpha`` is the time the current approach has been green.  Nothing
        is decided outside green: yellow and all-red belong to the safety
        manager.  The returned decision is *proposed*; :meth:`commit` makes
        it the state once the safety manager has accepted it.
        """
        cfg = self.config
        neighbours = list(neighbours)
        scores = self.scores(observation, neighbours)
        state = self.state
        current = state.current

        if current is None:
            first = next((d for d in self.order if scores[d].vehicles > 0), self.order[0])
            emergency = next((d for d, s in scores.items() if s.emergency), None)
            first = emergency or first
            return self._decision(
                CYCLE_START, first, NORMAL, scores, alpha,
                f"Cycle starts on {first}: first approach with traffic in the anticlockwise order "
                f"({' -> '.join(self.order)}).",
                green_s=cfg.g_norm_s,
            )
        if not green:
            return None

        here = scores[current]
        others = [s for d, s in scores.items() if d != current]

        # -- emergency vehicles ------------------------------------------
        emergency = next((s for s in scores.values() if s.emergency), None)
        if emergency is not None:
            if emergency.direction == current:
                return None  # keep it green while the vehicle is there
            if alpha < cfg.g_min_s:
                return None
            vehicle = observation.emergency_vehicle
            eta = getattr(vehicle, "eta_s", None)
            where = (
                f"arriving on {emergency.direction} in about {eta:.0f} s"
                + (f" from {vehicle.from_junction}" if getattr(vehicle, "from_junction", None) else "")
                + " (corridor green wave)"
                if eta is not None
                else f"on {emergency.direction}"
            )
            return self._decision(
                EMERGENCY_PREEMPTION, emergency.direction, PRIORITY, scores, alpha,
                f"Emergency vehicle {where}: {current} ends after its "
                f"{alpha:.0f} s green (minimum {cfg.g_min_s:.0f} s) and {emergency.direction} "
                f"gets priority green.",
                green_s=cfg.g_max_s, emergency=True,
            )
        if state.emergency:
            # The emergency vehicle has gone: back to the cycle.
            target = self.next_in_cycle(current, scores) or current
            if target == current:
                state.emergency = False
                state.mode = NORMAL
                return None
            return self._decision(
                PRIORITY_COMPLETED, target, NORMAL, scores, alpha,
                f"Emergency vehicle has cleared {current}: the cycle resumes at {target}.",
                green_s=cfg.g_norm_s,
            )

        best = max(others, key=lambda s: (s.score, s.queue, -self.order.index(s.direction))) if others else None

        # -- fairness: nobody waits for ever -----------------------------
        starving = [s for s in others if s.vehicles > 0 and s.max_wait_s >= cfg.starvation_s]
        if starving and alpha >= cfg.g_min_s and state.mode == NORMAL:
            worst = max(starving, key=lambda s: s.max_wait_s)
            return self._decision(
                STARVATION_GUARD, worst.direction, NORMAL, scores, alpha,
                f"{worst.direction} has waited {worst.max_wait_s:.0f} s (limit {cfg.starvation_s:.0f} s): "
                f"it is served next whatever the queues, so no approach waits without bound.",
                green_s=cfg.g_norm_s,
            )

        if state.hold_until is not None and alpha < state.hold_until and alpha < cfg.g_max_s:
            return None  # holding for a platoon (rule 2)

        if state.mode == PRIORITY:
            discharged = cfg.end_priority_on_discharge and alpha >= cfg.g_min_s and here.queue == 0
            if alpha < cfg.g_prio_s and not discharged:
                return None
            rivals = max((s.score for s in others), default=0.0)
            if (
                not discharged
                and here.queue >= cfg.theta
                and here.score >= rivals
                and alpha + cfg.hold_step_s <= cfg.g_max_s
            ):
                if not state.holding:
                    state.holding = True
                    return self._decision(
                        PRIORITY_HOLD, current, PRIORITY, scores, alpha,
                        f"Priority on {current} held: {here.queue} still queued "
                        f"(>= theta {cfg.theta}) and the highest score; at most "
                        f"{cfg.g_max_s:.0f} s in all.",
                        green_s=cfg.g_max_s, keeps=True,
                    )
                return None
            hold = self._platoon_hold(here, alpha, scores)
            if hold is not None:
                return hold
            resume = state.resume_after or current
            target = self.next_in_cycle(resume, scores)
            if target is None or target == current:
                target = self.next_in_cycle(current, scores)
            if target is None:
                state.mode, state.holding = NORMAL, False
                return None
            ended = "its queue has discharged" if discharged and alpha < cfg.g_prio_s else f"{here.queue} queued"
            return self._decision(
                PRIORITY_COMPLETED, target, NORMAL, scores, alpha,
                f"Priority on {current} complete after {alpha:.0f} s ({ended}): "
                f"the anticlockwise cycle resumes at {target}.",
                green_s=cfg.g_norm_s,
            )

        # -- NORMAL mode -------------------------------------------------
        def interrupt_score(item: ApproachScore) -> float:
            return item.score if cfg.early_green_interrupts else item.score - item.predicted_add

        if best is not None and alpha >= cfg.g_min_s:
            if interrupt_score(best) >= cfg.theta and interrupt_score(best) >= here.queue + cfg.delta:
                return self._decision(
                    PRIORITY_INTERRUPT, best.direction, PRIORITY, scores, alpha,
                    f"Queue threshold exceeded. {best.direction} has the highest queue "
                    f"({self._score_text(best)} >= theta {cfg.theta}) and leads {current} "
                    f"({here.queue}) by {best.score - here.queue:.0f} >= delta {cfg.delta}, "
                    f"after {alpha:.0f} s of green (minimum {cfg.g_min_s:.0f} s): priority preemption.",
                    green_s=cfg.g_prio_s,
                )

        boundary = alpha >= cfg.g_norm_s
        gap_out = (
            cfg.gap_out and alpha >= cfg.g_min_s and here.queue == 0 and here.vehicles == 0
        )
        forced = alpha >= cfg.g_max_s
        if not (boundary or gap_out or forced):
            return None
        if not forced:
            hold = self._platoon_hold(here, alpha, scores)
            if hold is not None:
                return hold
        if best is not None and best.score >= cfg.theta and not forced:
            return self._decision(
                PRIORITY_GRANTED_AT_CYCLE_BOUNDARY, best.direction, PRIORITY, scores, alpha,
                f"Normal green on {current} complete ({alpha:.0f} s). {best.direction} has the "
                f"highest score ({self._score_text(best)} >= theta {cfg.theta}): bounded priority "
                f"green of {cfg.g_prio_s:.0f} s.",
                green_s=cfg.g_prio_s,
            )
        target = self.next_in_cycle(current, scores)
        if target is None:
            if forced:
                target = self.order[(self.order.index(current) + 1) % len(self.order)]
            else:
                return None  # nobody else is waiting: stay green
        why = (
            f"{current} has emptied after {alpha:.0f} s (minimum {cfg.g_min_s:.0f} s)" if gap_out and not boundary
            else f"Normal green on {current} complete ({alpha:.0f} s)"
        )
        top = f"highest {best.direction} {self._score_text(best)}" if best is not None else "none waiting"
        return self._decision(
            NORMAL_CYCLE_COMPLETED, target, NORMAL, scores, alpha,
            f"{why}; no competing approach reached theta {cfg.theta} ({top}): "
            f"the anticlockwise cycle advances to {target}.",
            green_s=cfg.g_norm_s,
        )

    def commit(self, decision: Decision) -> None:
        """Make an accepted decision the agent's state."""
        cycle = decision.cycle or {}
        event = cycle.get("event")
        state = self.state
        if event in (PRIORITY_HOLD, PLATOON_HOLD):
            return
        previous = state.current
        state.hold_until = None
        state.platoon_held = False
        state.current = decision.stage.name
        state.mode = cycle.get("mode_after", NORMAL)
        state.holding = False
        state.emergency = event == EMERGENCY_PREEMPTION
        if state.mode == PRIORITY:
            # The cycle resumes after the priority approach (report 3.6).
            state.resume_after = decision.stage.name
        else:
            state.resume_after = None
        state.history.append(event or "")
        del state.history[:-50]
        _ = previous

    # -- records ------------------------------------------------------------

    def _score_text(self, item: ApproachScore) -> str:
        text = f"{item.queue}"
        if item.predicted_add:
            text += f" + {item.predicted_add} arriving from {item.incoming_from} {_due(item.incoming_eta_s, 'in')}"
        if item.penalty > 0:
            text += f" - {item.penalty:.0f} downstream"
        if item.predicted_add or item.penalty > 0:
            text += f" = {item.score:.0f}"
        return text

    def _decision(
        self,
        event: str,
        direction: str,
        mode_after: str,
        scores: dict[str, ApproachScore],
        alpha: float,
        reason: str,
        *,
        green_s: float,
        emergency: bool = False,
        keeps: bool = False,
    ) -> Decision:
        cfg = self.config
        chosen = scores[direction]
        current = self.state.current
        current_queue = scores[current].queue if current in scores else 0

        # Did the downstream term change the outcome?  A rival whose raw
        # queue would have qualified, held back by its penalty.
        influenced_by = avoided = None
        for item in scores.values():
            if item.direction in (direction, current) or item.penalty <= 0:
                continue
            raw_ok = item.queue >= cfg.theta and item.queue > chosen.score
            if raw_ok and item.score < max(cfg.theta, chosen.score + 1e-9):
                influenced_by, avoided = item.downstream_junction, item.direction
                break
        if influenced_by:
            held = scores[avoided]
            if held.downstream_blocked:
                why = f"{held.downstream_junction} {held.downstream_approach} is blocked by an incident"
            elif held.downstream_forecast is not None and held.downstream_forecast > held.downstream_queue + 0.5:
                why = (
                    f"{held.downstream_junction} {held.downstream_approach} queue {held.downstream_queue}, "
                    f"growing {held.downstream_trend:.0f}/min, is forecast at {held.downstream_forecast:.0f} "
                    f"in {cfg.predict_horizon_s:.0f} s > theta_down {cfg.theta_down}"
                )
            else:
                why = (
                    f"{held.downstream_junction} {held.downstream_approach} queue {held.downstream_queue} "
                    f"> theta_down {cfg.theta_down}"
                )
            reason += (
                f" {avoided} was held back: {why}, so releasing it would spill back "
                f"(theta_down {cfg.theta_down}; score {held.queue} - {held.penalty:.0f} = {held.score:.0f})."
            )

        for item in scores.values():
            if item.blocked or item.trapped:
                if item.trapped_counted:
                    reason += (
                        f" {item.direction} is partly blocked by an incident: its {item.trapped_counted} "
                        f"vehicles behind it squeeze past in the open lane and count towards its queue "
                        f"of {item.queue}."
                    )
                elif item.trapped:
                    reason += (
                        f" {item.direction} is blocked by an incident: {item.trapped} vehicles trapped "
                        f"behind it are not counted, as no green can move them; its queue of "
                        f"{item.queue} in front of the obstruction is served normally."
                    )
                else:
                    reason += f" {item.direction} is blocked by an incident."
        early = (
            event in (PRIORITY_INTERRUPT, PRIORITY_GRANTED_AT_CYCLE_BOUNDARY)
            and chosen.predicted_add > 0
            and chosen.queue - chosen.penalty < cfg.theta
        )
        if early:
            reason = (
                f"Early green (prediction): {chosen.incoming_from} is sending {chosen.incoming} vehicles "
                f"to {direction}, {_due(chosen.incoming_eta_s)}. " + reason
            )
        level = (
            "BLOCKED" if chosen.downstream_blocked
            else "CONGESTED" if chosen.downstream_queue > cfg.theta_down
            else "NORMAL"
        )
        cycle = {
            "event": event,
            "previous_direction": current,
            "direction": direction,
            "current_queue": current_queue,
            "priority_queue": chosen.queue,
            "downstream_occupancy": chosen.downstream_queue,
            "downstream_junction": chosen.downstream_junction,
            "downstream_level": level,
            "queue_threshold": cfg.theta,
            "margin": cfg.delta,
            "theta_down": cfg.theta_down,
            "mode_before": self.state.mode,
            "mode_after": mode_after,
            "green_elapsed_s": round(alpha, 1),
            "predictive": self.predictive,
            "early_green": early,
            "incoming": chosen.incoming,
            "incoming_from": chosen.incoming_from,
            "scores": {d: s.to_dict() for d, s in scores.items()},
        }
        stage = self.model.stage_by_name(direction)
        assert stage is not None
        score = StageScore(
            stage=direction,
            approaches=(direction,),
            total=chosen.score,
            queue_term=float(chosen.queue),
            density_term=0.0,
            wait_term=0.0,
            starvation_bonus=0.0,
            downstream_penalty=chosen.penalty,
            emergency_bonus=1000.0 if emergency else 0.0,
            incident_penalty=0.0,
            queued=chosen.queue,
            vehicles=chosen.vehicles,
            max_wait_s=chosen.max_wait_s,
            factors=[f"{event}: {reason}"],
            influenced_by=chosen.downstream_junction if chosen.penalty > 0 else None,
        )
        competing = [
            StageScore(
                stage=item.direction, approaches=(item.direction,), total=item.score,
                queue_term=float(item.queue), density_term=0.0, wait_term=0.0,
                starvation_bonus=0.0, downstream_penalty=item.penalty, emergency_bonus=0.0,
                incident_penalty=0.0, queued=item.queue, vehicles=item.vehicles,
                max_wait_s=item.max_wait_s, influenced_by=item.downstream_junction if item.penalty > 0 else None,
            )
            for item in scores.values() if item.direction != direction
        ]
        return Decision(
            junction_id=self.junction_id,
            stage=stage,
            green_s=green_s,
            score=score,
            competing=competing,
            reason=reason,
            current_stage=current,
            keeps_current=keeps or direction == current,
            emergency=emergency,
            influenced_by=influenced_by,
            avoided_stage=avoided,
            cycle=cycle,
        )


def _due(eta_s: float | None, prefix: str = "due in") -> str:
    """'due in about 7 s', or 'arriving now' when the platoon's front is here."""
    eta = eta_s or 0.0
    return "arriving now" if eta < 1.0 else f"{prefix} about {eta:.0f} s"


def _arrival(eta_s: float | None) -> str:
    eta = eta_s or 0.0
    return "are arriving now" if eta < 1.0 else f"arrive in about {eta:.0f} s"
