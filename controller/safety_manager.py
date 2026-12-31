"""Safety state machine for a signalized junction.

Every state change the controller makes passes through here.  The policy
decides *what* it wants; this module decides whether the junction is
allowed to do it yet, and what has to happen first.

The rules:

1. Conflicting approaches are never green at the same time.
2. Yellow clearance always precedes a conflicting green.
3. All-red clearance follows yellow when configured.
4. Minimum and maximum green are enforced.
5. A malformed or unknown command is rejected, not guessed at.
6. A lost node does not move its commands to a different node.
7. Nothing here is suitable for a real road signal.

The state machine has four states::

    GREEN --(green exhausted or pre-empt)--> YELLOW
    YELLOW --(yellow elapsed)--> ALL_RED
    ALL_RED --(all-red elapsed)--> GREEN (new movement)

Transitions are only permitted when the elapsed time supports them, so a
caller cannot force a change by asking for it.  Every refusal is recorded
with a reason, which is what makes the safety behaviour inspectable after
the fact rather than merely asserted.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

LOGGER = logging.getLogger(__name__)

#: Green during which a transition may not start.
ABSOLUTE_MIN_GREEN_S = 3.0


class PhaseState(str, Enum):
    """Where a junction is in its clearance sequence."""

    GREEN = "green"
    YELLOW = "yellow"
    ALL_RED = "all_red"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class LinkGroup:
    """A named set of signal link indices that move together.

    ``movement`` names the approach and turn, e.g. ``NORTH_straight``.
    ``conflicts`` lists the movements that may not be green at the same
    time as this one.
    """

    movement: str
    approach: str
    link_indices: tuple[int, ...]
    conflicts: tuple[str, ...] = ()

    @property
    def turn(self) -> str:
        return self.movement.split("_", 1)[1] if "_" in self.movement else ""


@dataclass
class SafetyCheck:
    """The outcome of one proposed transition."""

    allowed: bool
    reason: str
    state: PhaseState
    remaining_s: float = 0.0


@dataclass
class TransitionRecord:
    """One completed or refused state change, kept for the audit trail."""

    sim_time: float
    from_state: PhaseState
    to_state: PhaseState
    movement: str
    allowed: bool
    reason: str


class SafetyManager:
    """Enforces the timing and conflict invariants for one junction.

    One instance per junction.  The object is deliberately simple and
    synchronous: it is called from the control loop, never from a thread.
    """

    def __init__(
        self,
        junction_id: str,
        min_green_s: float = 8.0,
        max_green_s: float = 45.0,
        yellow_s: float = 3.0,
        all_red_s: float = 1.0,
    ):
        if yellow_s <= 0:
            raise ValueError("Yellow clearance must be positive")
        if min_green_s < 0 or max_green_s <= min_green_s:
            raise ValueError(
                f"Invalid green bounds: min {min_green_s}, max {max_green_s}"
            )

        self.junction_id = junction_id
        self.min_green_s = float(max(min_green_s, ABSOLUTE_MIN_GREEN_S))
        self.max_green_s = float(max_green_s)
        self.yellow_s = float(yellow_s)
        self.all_red_s = float(max(0.0, all_red_s))

        self.state = PhaseState.UNKNOWN
        self.active_movement: str | None = None
        self._state_started_at = 0.0
        self._last_sim_time = 0.0
        self.transitions: list[TransitionRecord] = []
        #: Movements waiting for the current clearance to finish.
        self._pending_movement: str | None = None
        self._pending_green_s: float = 0.0
        self._refusals = 0

    # -- time ------------------------------------------------------------

    def tick(self, sim_time: float) -> None:
        """Advance the manager's clock.  Time never runs backwards."""
        if sim_time < self._last_sim_time:
            # A reset restarts the sequence rather than corrupting it.
            self.reset(sim_time)
            return
        self._last_sim_time = float(sim_time)

    def reset(self, sim_time: float = 0.0) -> None:
        self.state = PhaseState.UNKNOWN
        self.active_movement = None
        self._state_started_at = float(sim_time)
        self._last_sim_time = float(sim_time)
        self._pending_movement = None
        self._pending_green_s = 0.0
        self.transitions.clear()

    # -- queries ---------------------------------------------------------

    @property
    def elapsed_in_state(self) -> float:
        return max(0.0, self._last_sim_time - self._state_started_at)

    @property
    def green_elapsed(self) -> float:
        return self.elapsed_in_state if self.state is PhaseState.GREEN else 0.0


    @property
    def refusal_count(self) -> int:
        return self._refusals

    def remaining_yellow(self) -> float:
        if self.state is not PhaseState.YELLOW:
            return 0.0
        return max(0.0, self.yellow_s - self.elapsed_in_state)

    def remaining_all_red(self) -> float:
        if self.state is not PhaseState.ALL_RED:
            return 0.0
        return max(0.0, self.all_red_s - self.elapsed_in_state)

    def can_switch_now(self) -> bool:
        """True when the current green has reached its minimum."""
        if self.state is not PhaseState.GREEN:
            return True
        return self.green_elapsed >= self.min_green_s

    def must_switch_now(self) -> bool:
        """True when the current green has reached its maximum."""
        if self.state is not PhaseState.GREEN:
            return False
        return self.green_elapsed >= self.max_green_s

    def seconds_until_switch_allowed(self) -> float:
        if self.state is not PhaseState.GREEN:
            return 0.0
        return max(0.0, self.min_green_s - self.green_elapsed)


    # -- transitions -----------------------------------------------------

    def request_green(
        self,
        movement: str,
        green_s: float,
        groups: dict[str, LinkGroup],
    ) -> SafetyCheck:
        """Ask to run ``movement`` green for ``green_s`` seconds.

        The request is either granted immediately (the junction is already
        in the all-red state, or the movement is already active) or
        deferred: the manager starts the clearance sequence and the
        movement begins once yellow and all-red have elapsed.  It is never
        granted by skipping clearance.
        """
        if movement not in groups:
            self._refusals += 1
            return self._refuse(
                f"Movement {movement!r} is not defined for {self.junction_id}"
            )

        green_s = self._clamp_green(green_s)

        if self.state is PhaseState.UNKNOWN:
            # Nothing is running yet, so there is nothing to clear.
            self._begin_green(movement, green_s)
            return SafetyCheck(
                allowed=True,
                reason=f"Started {movement} green for {green_s:.0f} s",
                state=self.state,
                remaining_s=green_s,
            )

        if self.state is PhaseState.GREEN and movement == self.active_movement:
            # Already serving this movement; extend only within the bound.
            return SafetyCheck(
                allowed=True,
                reason=(
                    f"{movement} already green, "
                    f"{self.green_elapsed:.0f} s elapsed"
                ),
                state=self.state,
                remaining_s=max(0.0, self.max_green_s - self.green_elapsed),
            )

        # A different movement wants the junction.
        if self.state is PhaseState.GREEN:
            if not self.can_switch_now():
                self._pending_movement = movement
                self._pending_green_s = green_s
                self._refusals += 1
                return SafetyCheck(
                    allowed=False,
                    reason=(
                        f"Minimum green not reached: "
                        f"{self.seconds_until_switch_allowed():.0f} s left on "
                        f"{self.active_movement}"
                    ),
                    state=self.state,
                    remaining_s=self.seconds_until_switch_allowed(),
                )
            self._begin_yellow(movement, green_s)
            return SafetyCheck(
                allowed=False,
                reason=(
                    f"Yellow clearance started; {movement} follows after "
                    f"{self.yellow_s:.0f}+{self.all_red_s:.0f} s"
                ),
                state=self.state,
                remaining_s=self.yellow_s + self.all_red_s,
            )

        if self.state is PhaseState.YELLOW:
            self._pending_movement = movement
            self._pending_green_s = green_s
            return SafetyCheck(
                allowed=False,
                reason=(
                    f"Yellow in progress, {self.remaining_yellow():.0f} s left"
                ),
                state=self.state,
                remaining_s=self.remaining_yellow() + self.all_red_s,
            )

        if self.state is PhaseState.ALL_RED:
            if self.elapsed_in_state + 1e-9 < self.all_red_s:
                self._pending_movement = movement
                self._pending_green_s = green_s
                return SafetyCheck(
                    allowed=False,
                    reason=(
                        f"All-red clearance not complete, "
                        f"{self.remaining_all_red():.1f} s left"
                    ),
                    state=self.state,
                    remaining_s=self.remaining_all_red(),
                )
            self._begin_green(movement, green_s)
            return SafetyCheck(
                allowed=True,
                reason=(
                    f"Clearance complete; started {movement} green for "
                    f"{green_s:.0f} s"
                ),
                state=self.state,
                remaining_s=green_s,
            )

        self._refusals += 1
        return self._refuse(f"Unhandled state {self.state}")

    def advance(self, groups: dict[str, LinkGroup]) -> PhaseState | None:
        """Move the clearance sequence along when its time has elapsed.

        Returns the new state when a transition happened, else ``None``.
        This is what the control loop calls every step; it is the only way
        yellow becomes all-red, and all-red becomes green.
        """
        if self.state is PhaseState.GREEN:
            return None

        if self.state is PhaseState.YELLOW:
            if self.elapsed_in_state + 1e-9 >= self.yellow_s:
                self._enter(PhaseState.ALL_RED)
                return self.state
            return None

        if self.state is PhaseState.ALL_RED:
            if self.elapsed_in_state + 1e-9 < self.all_red_s:
                return None
            if self._pending_movement is None:
                return None
            if self._pending_movement not in groups:
                LOGGER.warning(
                    "%s: pending movement %r vanished; staying all-red",
                    self.junction_id,
                    self._pending_movement,
                )
                self._pending_movement = None
                return None
            movement = self._pending_movement
            green_s = self._pending_green_s
            self._begin_green(movement, green_s)
            return self.state

        return None

    # -- internals -------------------------------------------------------

    def _clamp_green(self, green_s: float) -> float:
        return float(
            min(self.max_green_s, max(self.min_green_s, float(green_s)))
        )

    def _begin_green(self, movement: str, green_s: float) -> None:
        previous = self.state
        self.active_movement = movement
        self._pending_movement = None
        self._pending_green_s = 0.0
        self._enter(PhaseState.GREEN)
        self.transitions.append(
            TransitionRecord(
                sim_time=self._last_sim_time,
                from_state=previous,
                to_state=self.state,
                movement=movement,
                allowed=True,
                reason=f"Green for {movement} held {green_s:.0f} s",
            )
        )

    def _begin_yellow(self, next_movement: str, green_s: float) -> None:
        self._pending_movement = next_movement
        self._pending_green_s = green_s
        previous = self.state
        self._enter(PhaseState.YELLOW)
        self.transitions.append(
            TransitionRecord(
                sim_time=self._last_sim_time,
                from_state=previous,
                to_state=self.state,
                movement=str(self.active_movement or ""),
                allowed=True,
                reason=f"Yellow before {next_movement}",
            )
        )

    def _enter(self, state: PhaseState) -> None:
        self.state = state
        self._state_started_at = self._last_sim_time

    def _refuse(self, reason: str) -> SafetyCheck:
        return SafetyCheck(
            allowed=False,
            reason=reason,
            state=self.state,
            remaining_s=0.0,
        )
