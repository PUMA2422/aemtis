"""Explainability: why a junction did what it did.

The explanations here are built from the numbers the policy actually used.
Nothing is generated afterwards from the outcome, and nothing is invented
to sound plausible.  Each clause in a sentence is attached to the score
term that produced it, and a term that contributed nothing produces no
clause.  That is the claim this module is allowed to make, and it is
narrower than "explainable AI" in the research proposal: there is no SHAP,
no LIME and no surrogate model, because none is implemented.

The output has two forms:

* :func:`explain_decision` -- one sentence for the GUI, in the style an
  operator would read out loud;
* :func:`explain_decision` with ``detailed=True`` -- a factor table for the
  explanation pane and the run log, with every score component shown.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from controller.decision_policy import Decision, StageScore
from controller.observation import IST, JunctionObservation
from controller.safety_manager import PhaseState


def _count(value: int, noun: str) -> str:
    """``1 vehicle`` / ``2 vehicles`` -- these strings are read aloud."""
    return f"{value} {noun if value == 1 else noun + 's'}"


@dataclass(frozen=True)
class ExplanationFactor:
    """One contributing factor, with the value that produced it."""

    label: str
    value: str
    contribution: float
    direction: str  # "supporting" | "opposing" | "neutral"

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "value": self.value,
            "contribution": round(self.contribution, 2),
            "direction": self.direction,
        }


@dataclass(frozen=True)
class Explanation:
    """A decision with its supporting evidence."""

    junction_id: str
    junction_name: str
    timestamp: datetime
    sim_time: float
    headline: str
    detail: str
    stage: str
    green_s: float
    factors: tuple[ExplanationFactor, ...]
    alternatives: tuple[dict[str, Any], ...]
    source: str
    emergency: bool
    incident: str | None
    coordination: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "junction_name": self.junction_name,
            "timestamp": self.timestamp.isoformat(),
            "sim_time": round(self.sim_time, 2),
            "headline": self.headline,
            "detail": self.detail,
            "stage": self.stage,
            "green_s": round(self.green_s, 1),
            "factors": [factor.to_dict() for factor in self.factors],
            "alternatives": list(self.alternatives),
            "source": self.source,
            "emergency": self.emergency,
            "incident": self.incident,
            "coordination": self.coordination,
        }


def explain_decision(
    decision: Decision,
    observation: JunctionObservation,
    junction_name: str,
    *,
    sim_time: float = 0.0,
    phase_state: PhaseState | str = PhaseState.GREEN,
    safety_note: str | None = None,
    detailed: bool = True,
) -> Explanation:
    """Build the explanation for one decision."""
    score = decision.score
    factors = _factors(score, observation, decision)
    alternatives = tuple(
        {
            "stage": other.stage,
            "total": round(other.total, 1),
            "queued": other.queued,
            "reason": _short_reason(other),
        }
        for other in sorted(
            decision.competing, key=lambda item: item.total, reverse=True
        )
    )

    headline = _headline(decision, junction_name, phase_state)
    detail = _detail(decision, observation, factors, safety_note)

    return Explanation(
        junction_id=decision.junction_id,
        junction_name=junction_name,
        timestamp=datetime.now(IST),
        sim_time=sim_time,
        headline=headline,
        detail=detail,
        stage=decision.stage.name,
        green_s=decision.green_s,
        factors=tuple(factors) if detailed else (),
        alternatives=alternatives if detailed else (),
        source={
            "SIMULATED": "simulated",
            "CAMERA_YOLO": "camera",
            "MANUAL_EVENT": "operator",
            "EXTERNAL_API": "external",
        }.get(str(observation.source), str(observation.source)),
        emergency=decision.emergency,
        incident=(
            observation.incident.type.value if observation.incident else None
        ),
        coordination=decision.influenced_by,
    )


def _headline(
    decision: Decision,
    junction_name: str,
    phase_state: PhaseState | str,
) -> str:
    state = (
        phase_state.value if isinstance(phase_state, PhaseState) else str(phase_state)
    )
    verb = "holds" if decision.keeps_current else "starts"
    return (
        f"{junction_name}: {verb} {decision.stage.name} green "
        f"for {decision.green_s:.0f} s ({state})"
    )


def _detail(
    decision: Decision,
    observation: JunctionObservation,
    factors: list[ExplanationFactor],
    safety_note: str | None,
) -> str:
    parts: list[str] = [decision.reason]

    if decision.emergency and observation.emergency_vehicle is not None:
        vehicle = observation.emergency_vehicle
        parts.append(
            f"Priority vehicle {vehicle.vehicle_id} "
            f"({vehicle.vehicle_class}) reported on the "
            f"{vehicle.approach or 'corridor'}"
        )

    incident = observation.incident
    if incident is not None:
        parts.append(
            f"Incident in effect: {incident.type.value}"
            + (f" on {incident.approach}" if incident.approach else "")
        )
        if incident.note:
            parts.append(incident.note)

    camera_approaches = [
        direction
        for direction, reading in observation.approaches.items()
        if reading.from_camera
    ]
    if camera_approaches:
        confidence = max(
            (
                reading.confidence or 0.0
                for reading in observation.approaches.values()
                if reading.from_camera
            ),
            default=0.0,
        )
        parts.append(
            f"Counts on {', '.join(sorted(camera_approaches))} came from the "
            f"camera (confidence {confidence:.2f}), not the simulator"
        )

    if safety_note:
        parts.append(safety_note)

    # Mention any approach that would starve if this decision were ignored.
    starving = [
        direction
        for direction in decision.stage.approaches
        if observation.approach(direction).max_waiting_time >= 90
    ]
    if starving and not decision.emergency:
        waiting = ", ".join(
            f"{direction} {observation.approach(direction).max_waiting_time:.0f} s"
            for direction in starving
        )
        parts.append(f"Longest waits: {waiting}")

    return ". ".join(part.rstrip(".") for part in parts if part) + "."


def _factors(
    score: StageScore,
    observation: JunctionObservation,
    decision: Decision,
) -> list[ExplanationFactor]:
    """Turn each non-zero score term into a readable factor."""
    factors: list[ExplanationFactor] = []

    if score.queue_term:
        factors.append(
            ExplanationFactor(
                label="Queue pressure",
                value=f"{_count(score.queued, 'queued vehicle')} "
                f"× {score.queue_term / max(1, score.queued):.1f}",
                contribution=score.queue_term,
                direction="supporting",
            )
        )

    if score.density_term:
        factors.append(
            ExplanationFactor(
                label="Vehicle presence",
                value=f"{_count(score.vehicles, 'vehicle')} on the approaches",
                contribution=score.density_term,
                direction="supporting",
            )
        )

    if score.wait_term:
        factors.append(
            ExplanationFactor(
                label="Accumulated waiting",
                value=f"longest wait {score.max_wait_s:.0f} s",
                contribution=score.wait_term,
                direction="supporting",
            )
        )

    if score.starvation_bonus:
        factors.append(
            ExplanationFactor(
                label="Starvation protection",
                value="an approach passed the starvation threshold",
                contribution=score.starvation_bonus,
                direction="supporting",
            )
        )

    if score.emergency_bonus:
        factors.append(
            ExplanationFactor(
                label="Emergency priority",
                value=(
                    observation.emergency_vehicle.vehicle_id
                    if observation.emergency_vehicle
                    else "priority vehicle present"
                ),
                contribution=score.emergency_bonus,
                direction="supporting",
            )
        )

    if score.downstream_penalty:
        factors.append(
            ExplanationFactor(
                label="Downstream congestion",
                value=f"towards {score.influenced_by or 'a neighbour'}",
                contribution=-score.downstream_penalty,
                direction="opposing",
            )
        )

    if score.incident_penalty:
        factors.append(
            ExplanationFactor(
                label="Blocked approach",
                value="green on a blocked movement is wasted",
                contribution=-score.incident_penalty,
                direction="opposing",
            )
        )

    if decision.keeps_current:
        factors.append(
            ExplanationFactor(
                label="Continuity",
                value="the running stage scored highest",
                contribution=0.0,
                direction="neutral",
            )
        )

    return factors


def _short_reason(score: StageScore) -> str:
    if score.emergency_bonus:
        return "serves the priority vehicle"
    if score.queued == 0 and score.vehicles == 0:
        return "no traffic"
    text = f"{score.queued} queued"
    if score.downstream_penalty:
        text += f", -{score.downstream_penalty:.0f} downstream"
    if score.incident_penalty:
        text += ", blocked"
    return text


