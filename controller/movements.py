"""Movement and stage model for each junction.

Where the stage structure comes from
------------------------------------
Each junction in ``simulation/network/corridor.json`` carries a default
signal ``program``: the phases generated from the network's own conflict
matrix when the corridor was first built.  That program is the ground truth
for what may run together, so reusing its state strings cannot produce a
conflicting green.

The controller therefore does **not** invent phases.  It reads the green
phases out of the program, names them after the approaches they serve, and
lets the policy choose *which* stage to run and *for how long*.  Its
adaptive contribution is timing; the safety structure is inherited from the
network.

The same file maps each link index to an approach and a turn
(``links``/``movements``), which is what makes the stages nameable and the
explanations readable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controller.safety_manager import LinkGroup

LOGGER = logging.getLogger(__name__)

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")

OPPOSITE = {
    "NORTH": "SOUTH",
    "SOUTH": "NORTH",
    "EAST": "WEST",
    "WEST": "EAST",
}


@dataclass(frozen=True)
class Stage:
    """One green stage of a junction's plan.

    ``state`` is the exact signal state string (one character per link) for this stage, taken from
    the network's own program.  ``movements`` and ``approaches`` are the
    names the GUI and the explanations use.
    """

    name: str
    state: str
    movements: tuple[str, ...]
    approaches: tuple[str, ...]
    link_indices: tuple[int, ...]


@dataclass(frozen=True)
class JunctionModel:
    """Everything about one junction's signal structure."""

    junction_id: str
    link_count: int
    groups: dict[str, LinkGroup]
    stages: tuple[Stage, ...]
    movement_approach: dict[str, str]
    #: Duration of each green stage in the network's own fixed-time plan.
    plan_durations: tuple[float, ...] = ()
    yellow_s: float = 3.0
    all_red_s: float = 1.0

    def stage_by_name(self, name: str) -> Stage | None:
        for stage in self.stages:
            if stage.name == name:
                return stage
        return None

    def movements_for(self, approach: str) -> tuple[str, ...]:
        return tuple(
            movement
            for movement, movement_approach in self.movement_approach.items()
            if movement_approach == approach
        )

    @property
    def stage_groups(self) -> dict[str, LinkGroup]:
        """The stages as link groups, for the safety manager.

        The safety manager sequences *movements*, and the controller's unit
        of decision is the stage.  Rather than teaching the safety manager
        about stages, the stages are presented to it as movements that
        happen to light several links at once.  Every other stage of the
        same plan is a conflict, which is true by construction: two stages
        of one signal plan never run together.

        Building this per call rather than caching it keeps the model
        immutable, and the object is small enough that the cost does not
        matter at one decision per second.
        """
        groups: dict[str, LinkGroup] = {}
        for stage in self.stages:
            groups[stage.name] = LinkGroup(
                movement=stage.name,
                approach="/".join(stage.approaches),
                link_indices=stage.link_indices,
                conflicts=tuple(
                    other.name for other in self.stages if other is not stage
                ),
            )
        return groups

    def colour_of(self, state: str, movement: str) -> str:
        """Read one movement's colour out of a full state string."""
        group = self.groups.get(movement)
        if group is None or not group.link_indices:
            return "r"
        index = group.link_indices[0]
        if 0 <= index < len(state):
            return state[index]
        return "r"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_junction_models(
    network_path: Path,
    junction_ids: list[str] | None = None,
) -> dict[str, JunctionModel]:
    """Build a model for every junction from ``corridor.json``."""
    sections = _read_link_table(network_path)

    ids = junction_ids or sorted(sections) or ["J5", "J6", "J7"]
    models: dict[str, JunctionModel] = {}

    for junction_id in ids:
        section = sections.get(junction_id, {})
        program = section.get("program")
        try:
            models[junction_id] = _build_model(junction_id, section, program)
        except (KeyError, TypeError, ValueError, IndexError) as error:
            LOGGER.error(
                "Could not build the movement model for %s: %s; "
                "using the fallback two-stage model",
                junction_id,
                error,
            )
            models[junction_id] = _fallback_model(junction_id)

    return models


def _read_link_table(path: Path) -> dict[str, dict[str, Any]]:
    if not Path(path).exists():
        LOGGER.warning("Network file %s is missing", path)
        return {}
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        LOGGER.error("Could not read the network file %s: %s", path, error)
        return {}
    return raw.get("junctions", raw)


def _build_model(
    junction_id: str,
    section: dict[str, Any],
    program: dict[str, Any] | None,
) -> JunctionModel:
    if program is None:
        raise ValueError("no signal program in the network file")

    raw_movements: dict[str, list[int]] = section.get("movements", {})
    if not raw_movements:
        raise ValueError("no movements in the link table")

    movement_approach = {
        name: name.split("_", 1)[0] for name in raw_movements
    }

    phases = program["phases"]
    if not phases:
        raise ValueError("the program has no phases")

    link_count = len(phases[0]["state"])

    # -- green stages straight from the generated program ------------------
    #
    # A green stage is a phase containing at least one green.  Yellow and
    # all-red phases carry no green and are handled by the safety manager,
    # not chosen by the policy.
    green_phases = [
        phase for phase in phases if any(char in "gG" for char in phase["state"])
    ]
    if not green_phases:
        raise ValueError("the program has no green phase")

    stages: list[Stage] = []
    durations: list[float] = []

    for phase in green_phases:
        state = phase["state"]
        green = {
            index for index, character in enumerate(state)
            if character in "gG"
        }
        movements = tuple(
            sorted(
                (
                    movement
                    for movement, indices in raw_movements.items()
                    if green.intersection(indices)
                ),
                key=lambda name: (
                    DIRECTIONS.index(movement_approach[name])
                    if movement_approach[name] in DIRECTIONS
                    else 99,
                    name,
                ),
            )
        )
        approaches = tuple(
            sorted(
                {movement_approach[movement] for movement in movements},
                key=DIRECTIONS.index,
            )
        )
        stages.append(
            Stage(
                name="/".join(approaches),
                state=state,
                movements=movements,
                approaches=approaches,
                link_indices=tuple(sorted(green)),
            )
        )
        durations.append(float(phase["duration"]))

    # -- yellow and all-red times from the same program --------------------
    yellow_s = 0.0
    all_red_s = 0.0
    for phase in phases:
        state = phase["state"]
        if "y" in state:
            yellow_s = max(yellow_s, float(phase["duration"]))
        elif all(char == "r" for char in state):
            all_red_s = max(all_red_s, float(phase["duration"]))
    yellow_s = yellow_s or 3.0

    # -- conflict graph ----------------------------------------------------
    #
    # Built from what the generated program actually does: two movements
    # conflict when no single green phase ever lights both.  That is a
    # conservative, data-derived definition, and it is what the safety
    # manager uses to reject a hand-built state.
    groups: dict[str, LinkGroup] = {}

    for movement, indices in raw_movements.items():
        index = indices[0] if indices else -1
        conflicts = tuple(
            sorted(
                other
                for other, other_indices in raw_movements.items()
                if other != movement
                and other_indices
                and not any(
                    phase["state"][index] in "gG"
                    and phase["state"][other_indices[0]] in "gG"
                    for phase in green_phases
                )
                if 0 <= index < link_count
                and 0 <= other_indices[0] < link_count
            )
        )
        groups[movement] = LinkGroup(
            movement=movement,
            approach=movement_approach[movement],
            link_indices=tuple(sorted(indices)),
            conflicts=conflicts,
        )

    return JunctionModel(
        junction_id=junction_id,
        link_count=link_count,
        groups=groups,
        stages=tuple(stages),
        movement_approach=movement_approach,
        plan_durations=tuple(durations),
        yellow_s=yellow_s,
        all_red_s=all_red_s,
    )


def _fallback_model(junction_id: str) -> JunctionModel:
    """A two-stage model for when the network or link table is unavailable.

    The state strings match the standard four-arm layout that
    ``netconvert`` produces, including the permissive right turns (``g``)
    that left-hand traffic requires.  It exists so a missing file produces
    a working demonstration with an honest log line, not a crash.
    """
    ns_state = "rrrrGGGgrrrrGGGg"
    ew_state = "GGGgrrrrGGGgrrrr"

    movements = {
        f"{approach}_{turn}": [index]
        for approach, base in (
            ("EAST", 0),
            ("SOUTH", 4),
            ("WEST", 8),
            ("NORTH", 12),
        )
        for index, turn in zip(
            range(base, base + 4), ("left", "straight", "straight", "right")
        )
    }
    movement_approach = {
        name: name.split("_", 1)[0] for name in movements
    }

    groups = {
        movement: LinkGroup(
            movement=movement,
            approach=movement_approach[movement],
            link_indices=tuple(indices),
        )
        for movement, indices in movements.items()
    }

    def build(name, state):
        green = tuple(
            index for index, char in enumerate(state) if char in "gG"
        )
        served = tuple(
            sorted(
                (
                    movement
                    for movement, indices in movements.items()
                    if set(indices) & set(green)
                ),
                key=lambda movement: (
                    DIRECTIONS.index(movement_approach[movement]),
                    movement,
                ),
            )
        )
        approaches = tuple(
            sorted(
                {movement_approach[movement] for movement in served},
                key=DIRECTIONS.index,
            )
        )
        return Stage(
            name=name,
            state=state,
            movements=served,
            approaches=approaches,
            link_indices=green,
        )

    return JunctionModel(
        junction_id=junction_id,
        link_count=16,
        groups=groups,
        stages=(build("NORTH/SOUTH", ns_state), build("EAST/WEST", ew_state)),
        movement_approach=movement_approach,
        plan_durations=(41.0, 41.0),
        yellow_s=3.0,
        all_red_s=1.0,
    )


#: The report's cycle order (section 3.6): North, West, South, East.
ANTICLOCKWISE = ("NORTH", "WEST", "SOUTH", "EAST")


def split_phase_model(model: JunctionModel, order: tuple[str, ...] = ANTICLOCKWISE) -> JunctionModel:
    """The same junction with one stage per approach (split phasing).

    Each approach gets every one of its movements on a protected green
    while all other approaches are red, so no turn has to yield to an
    opposing flow.  The stages are named after their approach and listed
    in the cycle order.  Mutual exclusion holds by construction: two
    approaches' stages never share a green link.
    """
    from dataclasses import replace

    stages: list[Stage] = []
    for direction in order:
        movements = tuple(sorted(model.movements_for(direction)))
        indices = sorted(
            {index for movement in movements for index in model.groups[movement].link_indices}
        )
        if not indices:
            continue
        state = "".join("G" if index in indices else "r" for index in range(model.link_count))
        stages.append(
            Stage(
                name=direction,
                state=state,
                movements=movements,
                approaches=(direction,),
                link_indices=tuple(indices),
            )
        )
    return replace(model, stages=tuple(stages), plan_durations=())
