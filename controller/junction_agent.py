"""One agent per junction.

The agent owns the control loop for a single junction: it reads its
observation, asks the policy for a decision, puts that decision through the
safety state machine, and tells the application what to apply.  It never
touches the simulator or a serial port itself -- the application does that -- which
is what lets the whole policy be tested with no simulator running.

The agent is not a reinforcement-learning agent.  It is a rule-driven
control object with local state, and the module is named "agent" only
because the system architecture calls it one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from controller.decision_policy import (
    Decision,
    NeighbourReport,
    PolicyConfig,
    StageScore,
    choose_stage,
    fixed_time_plan,
)
from controller.cycle_policy import PLATOON_HOLD, PRIORITY_HOLD, CycleConfig, CyclePolicy
from controller.movements import JunctionModel, split_phase_model
from controller.observation import IST, JunctionObservation
from controller.safety_manager import PhaseState, SafetyManager, SafetyCheck
from controller.settings import DEFAULT_MODE, JunctionConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class ActuationRequest:
    """What the application should do to the simulator and the LEDs."""

    junction_id: str
    state_string: str
    stage_name: str
    colours: dict[str, str]
    green_s: float
    phase_state: PhaseState
    reason: str
    decision: Decision | None = None


@dataclass
class AgentStatus:
    """Read-only view of the agent, for the GUI."""

    junction_id: str
    stage: str
    phase_state: str
    time_on_stage_s: float
    green_remaining_s: float
    last_decision_at: datetime | None
    decisions_made: int
    refusals: int
    last_reason: str


class JunctionAgent:
    """Controls one junction, one decision at a time."""

    def __init__(
        self,
        junction: JunctionConfig,
        model: JunctionModel,
        config: PolicyConfig,
        *,
        mode: str = DEFAULT_MODE,
        policy: str = "anticlockwise",
        cycle_config: CycleConfig | None = None,
    ):
        self.junction = junction
        self.config = config
        self.mode = mode
        self.policy = policy
        #: Decisions that change nothing on the street (a priority hold) but
        #: still belong in the decision log.  The application drains them.
        self.pending_records: list[Decision] = []
        #: A cycle decision the safety manager is carrying out (yellow and
        #: all-red first); it becomes the cycle's state when its green starts.
        self._proposed: Decision | None = None
        #: Per approach: (last queue, last time, moving-average growth in
        #: vehicles per minute), for the trend shared with neighbours.
        self._trend: dict[str, tuple[int, float, float]] = {}

        if policy == "anticlockwise":
            # The report's controller: one approach at a time, in the
            # anticlockwise order, with its own timing (Table 3.4).
            cycle = cycle_config or CycleConfig()
            self.model = split_phase_model(model, cycle.order)
            from dataclasses import replace

            self.config = replace(
                config,
                min_green_s=cycle.g_min_s,
                max_green_s=cycle.g_max_s,
                fixed_green_s=cycle.fixed_green_s,
            )
            self.cycle: CyclePolicy | None = CyclePolicy(
                junction.id, self.model, cycle, self.config, coordinated=mode in ("coordinated", "predictive")
            )
            yellow_s = max(model.yellow_s, cycle.yellow_s)
            all_red_s = max(model.all_red_s, cycle.all_red_s)
        else:
            self.model = model
            self.cycle = None
            yellow_s, all_red_s = model.yellow_s, model.all_red_s

        self.safety = SafetyManager(
            junction_id=junction.id,
            min_green_s=self.config.min_green_s,
            max_green_s=self.config.max_green_s,
            yellow_s=yellow_s,
            all_red_s=all_red_s,
        )

        self.last_observation: JunctionObservation | None = None
        self.last_decision: Decision | None = None
        self.last_decision_at: datetime | None = None
        self.decisions_made = 0

        self._current_stage: str | None = None
        self._stage_started_sim: float = 0.0
        self._sim_time: float = 0.0
        #: True once the first decision has been applied.
        self._initialised = False

    # -- time ------------------------------------------------------------

    def tick(self, sim_time: float) -> None:
        self._sim_time = float(sim_time)
        self.safety.tick(sim_time)

    # -- the loop --------------------------------------------------------

    def observe(self, observation: JunctionObservation) -> None:
        self.last_observation = observation

    def decide(
        self,
        neighbours: list[NeighbourReport] | None = None,
    ) -> Decision | None:
        """Produce the next decision, or ``None`` if nothing should change.

        A decision is produced when the junction is due to reconsider its
        stage -- at the start, when the current stage has run its course,
        or when the policy would prefer a different stage.  The agent does
        not force a change: the safety manager decides whether the change
        is permitted yet.
        """
        if self.last_observation is None:
            return None

        decision = choose_stage(
            self.last_observation,
            self.model,
            self.config,
            current_stage=self._current_stage,
            time_on_stage_s=self.time_on_stage_s,
            neighbours=neighbours or (),
            mode=self.mode,
        )

        self.last_decision = decision
        self.last_decision_at = datetime.now(IST)
        self.decisions_made += 1
        return decision

    def apply(self, decision: Decision) -> SafetyCheck:
        """Put a decision through the safety state machine."""
        check = self.safety.request_green(
            decision.stage.name,
            decision.green_s,
            self.model.stage_groups,
        )
        if check.allowed:
            self._current_stage = decision.stage.name
            self._stage_started_sim = self._sim_time
        return check

    def advance(self) -> PhaseState | None:
        """Let the safety manager move yellow and all-red along."""
        previous = self.safety.state
        new_state = self.safety.advance(self.model.stage_groups)
        if new_state is not None:
            if new_state is PhaseState.GREEN:
                self._current_stage = self.safety.active_movement
                self._stage_started_sim = self._sim_time
                proposed = self._proposed
                if self.cycle is not None and proposed is not None:
                    if proposed.stage.name == self._current_stage and proposed.cycle:
                        self.cycle.commit(proposed)
                    self._proposed = None
            LOGGER.debug(
                "%s: %s -> %s", self.junction.id, previous.value, new_state.value
            )
        return new_state

    def step(
        self,
        observation: JunctionObservation,
        sim_time: float,
        neighbours: list[NeighbourReport] | None = None,
    ) -> ActuationRequest | None:
        """One complete control step for this junction.

        Returns an actuation request when the simulator state should change,
        otherwise ``None``.  The application applies whatever comes back.
        """
        self.tick(sim_time)
        self.observe(observation)

        before = self.safety.state

        # Clearance sequence first: whatever the policy wants, yellow and
        # all-red must finish before a new stage may start.
        transition = self.advance()

        if transition is not None:
            return self._actuation_for_current(reason="clearance complete")

        request = self._request_for_step(neighbours)

        # Entering yellow is not a permitted *switch* -- the request that
        # caused it is deferred -- so the request path returns nothing.  The
        # yellow itself still has to be shown: without this the junction
        # would drop from green to all-red with no amber phase at all, both
        # in the simulator and on the LEDs.
        if (
            request is None
            and self.safety.state is PhaseState.YELLOW
            and before is not PhaseState.YELLOW
        ):
            return self._actuation_for_current(reason="yellow clearance started")

        return request

    def _request_for_step(
        self, neighbours: list[NeighbourReport] | None
    ) -> ActuationRequest | None:
        """The policy half of :meth:`step`, once clearance is settled."""
        if self.mode == "fixed":
            return self._fixed_step()
        if self.cycle is not None:
            return self._cycle_step(neighbours)

        if self.safety.state is PhaseState.GREEN and self.safety.must_switch_now():
            decision = self.decide(neighbours)
            if decision is not None and decision.stage.name == self._current_stage:
                # The policy still wants this stage; the maximum green is a
                # hard bound, so it switches to whichever stage is next best.
                alternative = self._best_alternative()
                if alternative is not None:
                    check = self.apply(alternative)
                    return self._request(alternative, check)
            if decision is not None:
                check = self.apply(decision)
                return self._request(decision, check)

        decision = self.decide(neighbours)
        if decision is None:
            return None

        if not self._initialised:
            check = self.apply(decision)
            self._initialised = True
            return self._request(decision, check)

        if decision.stage.name == self._current_stage:
            # Keep the current stage; report the remaining time so the GUI
            # countdown stays live, but do not rewrite the state string.
            return None

        if not self.safety.can_switch_now():
            return None

        check = self.apply(decision)
        return self._request(decision, check)

    def _cycle_step(
        self, neighbours: list[NeighbourReport] | None
    ) -> ActuationRequest | None:
        """The anticlockwise cycle with bounded priority (report 3.6)."""
        assert self.cycle is not None
        observation = self.last_observation
        if observation is None:
            return None
        self.cycle.coordinated = self.mode in ("coordinated", "predictive")
        self.cycle.predictive = self.mode == "predictive"
        green = self.safety.state is PhaseState.GREEN
        if self._initialised and not green:
            return None
        alpha = self.safety.green_elapsed if self._initialised else 0.0
        decision = self.cycle.decide(observation, alpha, neighbours or (), green=True)
        if decision is None:
            return None
        self.last_decision = decision
        self.last_decision_at = datetime.now(IST)
        self.decisions_made += 1

        if (decision.cycle or {}).get("event") in (PRIORITY_HOLD, PLATOON_HOLD):
            self.cycle.commit(decision)
            self.pending_records.append(decision)
            return None
        if self._initialised:
            if decision.stage.name == self._current_stage:
                return None
            if not self.safety.can_switch_now():
                return None
        check = self.apply(decision)
        if check.allowed:
            self.cycle.commit(decision)
            self._proposed = None
            self._initialised = True
        elif self.safety.state is PhaseState.YELLOW:
            # Deferred behind the clearance sequence: the green comes later.
            self._proposed = decision
        return self._request(decision, check)

    def drain_records(self) -> list[Decision]:
        records, self.pending_records = self.pending_records, []
        return records

    def _fixed_step(self) -> ActuationRequest | None:
        """Run the network's own constant-time plan.

        This is the baseline the adaptive policy is measured against.  It
        deliberately shares everything except the *choice*: the same safety
        manager sequences yellow and all-red, the same actuation request is
        produced, and the same log records the decision.  The only thing
        missing is any dependence on the observation.

        A fixed-time plan that used a different safety path would not be a
        fair comparison, so it does not have one.
        """
        plan = fixed_time_plan(self.model, self.config)
        if not plan:
            return None

        names = [stage.name for stage, _ in plan]

        if not self._initialised:
            stage, duration = plan[0]
            decision = self._fixed_decision(stage, duration, names)
            check = self.apply(decision)
            self._initialised = True
            return self._request(decision, check)

        current = self._current_stage
        index = names.index(current) if current in names else -1
        stage, duration = plan[(index + 1) % len(plan)] if index >= 0 else plan[0]

        held = self.time_on_stage_s
        if current is not None and index >= 0:
            if held + 1e-9 < duration:
                return None
            if not self.safety.can_switch_now():
                return None

        decision = self._fixed_decision(stage, duration, names)
        check = self.apply(decision)
        if not check.allowed and self.safety.state is PhaseState.YELLOW:
            self._proposed = decision
        return self._request(decision, check)

    def _fixed_decision(
        self, stage: Any, duration: float, names: list[str]
    ) -> Decision:
        """A decision record for a fixed-time change, with no scoring."""
        score = StageScore(
            stage=stage.name,
            approaches=stage.approaches,
            total=0.0,
            queue_term=0.0,
            density_term=0.0,
            wait_term=0.0,
            starvation_bonus=0.0,
            downstream_penalty=0.0,
            emergency_bonus=0.0,
            incident_penalty=0.0,
            queued=0,
            vehicles=0,
            max_wait_s=0.0,
            factors=["fixed-time plan: the observation is not consulted"],
        )
        self.last_decision_at = datetime.now(IST)
        self.decisions_made += 1
        decision = Decision(
            junction_id=self.junction.id,
            stage=stage,
            green_s=duration,
            score=score,
            competing=[],
            reason=(
                f"Fixed-time plan: {stage.name} for {duration:.0f} s "
                f"(stage {names.index(stage.name) + 1} of {len(names)})"
            ),
            current_stage=self._current_stage,
            keeps_current=stage.name == self._current_stage,
        )
        self.last_decision = decision
        return decision

    def _best_alternative(self) -> Decision | None:
        """Choose the highest-scoring stage other than the running one."""
        if self.last_observation is None:
            return None
        decision = choose_stage(
            self.last_observation,
            self.model,
            self.config,
            current_stage=None,
            time_on_stage_s=0.0,
            mode=self.mode,
        )
        if decision.stage.name == self._current_stage:
            alternatives = [
                score
                for score in decision.competing
                if score.stage != self._current_stage
            ]
            if not alternatives:
                return None
            best = max(alternatives, key=lambda score: score.total)
            stage = self.model.stage_by_name(best.stage)
            if stage is None:
                return None
            from controller.decision_policy import choose_green_time, explain

            green_s = choose_green_time(
                best, self.last_observation, self.config, keeps_current=False
            )
            return Decision(
                junction_id=self.junction.id,
                stage=stage,
                green_s=green_s,
                score=best,
                competing=[s for s in decision.competing if s is not best],
                reason=explain(best, self._current_stage, False, green_s, self.config),
                current_stage=self._current_stage,
                keeps_current=False,
            )
        return decision

    def _request(
        self, decision: Decision, check: SafetyCheck
    ) -> ActuationRequest | None:
        """Convert a permitted decision into an actuation request."""
        if not check.allowed:
            LOGGER.debug(
                "%s: transition deferred (%s)", self.junction.id, check.reason
            )
            return None
        return ActuationRequest(
            junction_id=self.junction.id,
            state_string=decision.stage.state,
            stage_name=decision.stage.name,
            colours=self.colours_for_state(decision.stage.state),
            green_s=decision.green_s,
            phase_state=self.safety.state,
            reason=decision.reason,
            decision=decision,
        )

    def _actuation_for_current(self, reason: str) -> ActuationRequest | None:
        """Rebuild the request for whatever the safety manager just entered."""
        stage = (
            self.model.stage_by_name(self._current_stage)
            if self._current_stage
            else None
        )

        if self.safety.state is PhaseState.GREEN and stage is not None:
            return ActuationRequest(
                junction_id=self.junction.id,
                state_string=stage.state,
                stage_name=stage.name,
                colours=self.colours_for_state(stage.state),
                green_s=self.safety.max_green_s,
                phase_state=self.safety.state,
                reason=reason,
            )

        if self.safety.state is PhaseState.YELLOW:
            return ActuationRequest(
                junction_id=self.junction.id,
                state_string=self.yellow_state(),
                stage_name=self._current_stage or "",
                colours=self.colours_for_state(self.yellow_state()),
                green_s=self.safety.yellow_s,
                phase_state=self.safety.state,
                reason=(
                    f"{self._proposed.reason} (yellow clearance started)"
                    if self.cycle is not None and self._proposed is not None
                    else reason
                ),
                # The cycle's decision is logged when its change begins.
                decision=self._proposed if self.cycle is not None else None,
            )

        if self.safety.state is PhaseState.ALL_RED:
            return ActuationRequest(
                junction_id=self.junction.id,
                state_string=self.all_red_state(),
                stage_name="all red",
                colours={direction: "RED" for direction in self.junction.directions()},
                green_s=self.safety.all_red_s,
                phase_state=self.safety.state,
                reason=reason,
            )

        return None

    # -- state strings ---------------------------------------------------

    def yellow_state(self) -> str:
        """Yellow on exactly the links that were green, red everywhere else."""
        stage = (
            self.model.stage_by_name(self._current_stage)
            if self._current_stage
            else None
        )
        if stage is None:
            return self.all_red_state()
        return "".join(
            "y" if character in "gG" else "r" for character in stage.state
        )

    def all_red_state(self) -> str:
        return "r" * self.model.link_count

    def colours_for_state(self, state: str) -> dict[str, str]:
        """Per-direction colours for the LEDs and the GUI.

        A direction is ``GREEN`` if any of its movements is green, else
        ``YELLOW`` if any is yellow, else ``RED``.  This is the same rule
        the Arduino node applies, so the dashboard and the LEDs agree.
        """
        colours: dict[str, str] = {}
        for direction in self.junction.directions():
            characters = [
                self.model.colour_of(state, movement)
                for movement in self.model.movements_for(direction)
            ]
            if any(character in "gG" for character in characters):
                colours[direction] = "GREEN"
            elif any(character == "y" for character in characters):
                colours[direction] = "YELLOW"
            else:
                colours[direction] = "RED"
        return colours

    # -- views -----------------------------------------------------------

    @property
    def current_stage(self) -> str | None:
        return self._current_stage

    @property
    def time_on_stage_s(self) -> float:
        return max(0.0, self._sim_time - self._stage_started_sim)

    @property
    def green_remaining_s(self) -> float:
        if self.safety.state is not PhaseState.GREEN:
            return 0.0
        return max(0.0, self.safety.max_green_s - self.safety.green_elapsed)

    def neighbour_report(self) -> NeighbourReport:
        """Build the compact summary this agent shares with its neighbours.

        Only queues heading *towards* each neighbour would be useful, but this
        network's arms are short and symmetric, so the report simply carries
        every approach.  The consumer decides which one matters.
        """
        observation = self.last_observation
        queues: dict[str, int] = {}
        congestion: dict[str, float] = {}

        blocked: list[str] = []
        if observation is not None:
            incident = getattr(observation, "incident", None)
            for direction in self.junction.directions():
                reading = observation.approach(direction)
                # Everyone waiting on the link, including vehicles held
                # behind an incident: that is what a neighbour sending
                # traffic here needs to know.
                queues[direction] = reading.queued_count + int(getattr(reading, "trapped_count", 0) or 0)
                congestion[direction] = round(reading.congestion, 3)
                if getattr(reading, "blocked_lanes", 0) or (
                    incident is not None and getattr(incident, "approach", None) == direction
                ):
                    blocked.append(direction)

        releasing = (
            (self._current_stage,)
            if self._current_stage
            else ()
        )
        trend = self._update_trend(observation)
        platoons = self._platoons(observation)

        return NeighbourReport(
            junction_id=self.junction.id,
            sim_time=self._sim_time,
            queues=queues,
            congestion=congestion,
            releasing_towards=releasing,
            emergency_approach=(
                observation.emergency_vehicle.approach
                if observation and observation.emergency_vehicle
                else None
            ),
            blocked=tuple(blocked),
            trend=trend,
            platoons=platoons,
        )

    # -- statistics shared with neighbours ------------------------------

    def _update_trend(self, observation: JunctionObservation | None) -> dict[str, float]:
        """Queue growth per approach, vehicles per minute, smoothed over ~1 min."""
        import math

        out: dict[str, float] = {}
        if observation is None:
            return out
        for direction in self.junction.directions():
            queue = observation.approach(direction).queued_count
            last = self._trend.get(direction)
            if last is None:
                self._trend[direction] = (queue, self._sim_time, 0.0)
                out[direction] = 0.0
                continue
            last_queue, last_time, average = last
            dt = self._sim_time - last_time
            if dt > 0:
                rate = (queue - last_queue) / dt * 60.0
                weight = 1.0 - math.exp(-dt / 60.0)
                average = (1.0 - weight) * average + weight * rate
                self._trend[direction] = (queue, self._sim_time, average)
            out[direction] = average
        return out

    def _platoons(self, observation: JunctionObservation | None) -> tuple[tuple[str, str, int, float], ...]:
        """The vehicles this junction is sending towards each neighbour now.

        While a stage is green, every vehicle on its approaches will cross
        within the next half minute or so (two lanes discharge about one
        vehicle a second).  Each approach's vehicles are split over its
        exits as the policy's turning weights do, and only exits that lead
        to a neighbour are reported.
        """
        from controller.decision_policy import _exits_to_neighbours

        if observation is None or self.safety.state is not PhaseState.GREEN or not self._current_stage:
            return ()
        stage = self.model.stage_by_name(self._current_stage)
        if stage is None:
            return ()
        totals: dict[tuple[str, str], float] = {}
        for approach in stage.approaches:
            vehicles = min(30, observation.approach(approach).vehicle_count)
            for neighbour_id, arrival, share in _exits_to_neighbours(approach, self.model, self.config):
                key = (neighbour_id, arrival)
                totals[key] = totals.get(key, 0.0) + vehicles * share
        released = round(self.safety.green_elapsed, 1)
        return tuple(
            (neighbour_id, arrival, int(round(count)), released)
            for (neighbour_id, arrival), count in sorted(totals.items())
            if count >= 1.0
        )

    def status(self) -> AgentStatus:
        return AgentStatus(
            junction_id=self.junction.id,
            stage=self._current_stage or "starting",
            phase_state=self.safety.state.value,
            time_on_stage_s=round(self.time_on_stage_s, 1),
            green_remaining_s=round(self.green_remaining_s, 1),
            last_decision_at=self.last_decision_at,
            decisions_made=self.decisions_made,
            refusals=self.safety.refusal_count,
            last_reason=self.last_decision.reason if self.last_decision else "",
        )

    def reset(self, sim_time: float = 0.0) -> None:
        self.safety.reset(sim_time)
        self._current_stage = None
        self._stage_started_sim = sim_time
        self._initialised = False
        self.last_observation = None
        self.last_decision = None
        self.pending_records = []
        self._proposed = None
        if self.cycle is not None:
            from controller.cycle_policy import CycleState

            self.cycle.state = CycleState()
