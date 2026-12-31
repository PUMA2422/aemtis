"""Observation model and normaliser.

Every number the agents act on passes through this module, and every number
carries the label of where it came from.  That is the whole point of the
observation data contract: the demonstration mixes
three kinds of input -- a simulator, a camera and operator-injected events
-- and a decision must never be presented as if all of them were measured
the same way.

The contract::

    {
      "junction_id": "J6",
      "timestamp": "2026-11-05T10:15:00+05:30",
      "source": "SIMULATED",
      "approaches": {
        "NORTH": {"vehicle_count": 12, "queue_length": 8, ...},
        ...
      },
      "emergency_vehicle": false,
      "incident": null,
      "confidence": null
    }
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any


#: India Standard Time.  Used so logs and explanations read in local time.
IST = timezone(timedelta(hours=5, minutes=30))


class Source(str, Enum):
    """Where a number came from.  Never combine two of these silently."""

    SIMULATED = "SIMULATED"
    CAMERA_YOLO = "CAMERA_YOLO"
    MANUAL_EVENT = "MANUAL_EVENT"
    EXTERNAL_API = "EXTERNAL_API"

    def __str__(self) -> str:  # makes f-strings render the label
        return self.value


class IncidentType(str, Enum):
    BLOCKAGE = "blockage"
    ACCIDENT = "accident"
    ROADWORK = "roadwork"
    OTHER = "other"


@dataclass(frozen=True)
class Incident:
    """Something that makes an approach unusable or unusually slow."""

    type: IncidentType
    approach: str | None = None
    junction_id: str | None = None
    source: Source = Source.MANUAL_EVENT
    note: str = ""
    since: datetime | None = None
    until: datetime | None = None

    def is_active(self, now: datetime) -> bool:
        if self.until is not None and now >= self.until:
            return False
        if self.since is not None and now < self.since:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "approach": self.approach,
            "junction_id": self.junction_id,
            "source": self.source.value,
            "note": self.note,
            "since": self.since.isoformat() if self.since else None,
            "until": self.until.isoformat() if self.until else None,
        }


@dataclass(frozen=True)
class EmergencyVehicle:
    """A priority vehicle that a junction should clear the way for."""

    vehicle_id: str
    vehicle_class: str = "ambulance"
    approach: str | None = None
    junctions: tuple[str, ...] = ()
    source: Source = Source.SIMULATED
    reported_at: datetime | None = None
    confidence: float | None = None
    #: Seconds until it reaches this junction's stop line, when it is still
    #: on its way (a green-wave request from upstream); None once it is on
    #: the junction's own approach.
    eta_s: float | None = None
    #: The junction it was last seen leaving, for a green-wave request.
    from_junction: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "eta_s": None if self.eta_s is None else round(self.eta_s, 1),
            "from_junction": self.from_junction,
            "vehicle_id": self.vehicle_id,
            "vehicle_class": self.vehicle_class,
            "approach": self.approach,
            "junctions": list(self.junctions),
            "source": self.source.value,
            "reported_at": (
                self.reported_at.isoformat() if self.reported_at else None
            ),
            "confidence": self.confidence,
        }


@dataclass
class ApproachObservation:
    """One approach's traffic state, with its provenance."""

    direction: str
    vehicle_count: int = 0
    queue_length: float = 0.0
    queued_count: int = 0
    occupancy: float = 0.0
    mean_speed: float = 0.0
    max_waiting_time: float = 0.0
    #: Metres from the stop line to the back of the queue, for the GUI.
    queue_length_m: float = 0.0
    source: Source = Source.SIMULATED
    confidence: float | None = None
    updated_at: datetime | None = None
    #: Seconds since the underlying measurement was taken.
    age_s: float = 0.0
    #: True when this approach was replaced by camera data.
    from_camera: bool = False
    #: Vehicles stuck behind an incident: not counted above, because they
    #: cannot be served however long the green.
    trapped_count: int = 0
    #: Vehicles present by class, for the concept-change indicator.
    class_counts: dict[str, int] = field(default_factory=dict)
    #: Metres between the entry of the approach and the back of its queue
    #: (None: no queue).  Near zero on a link between two junctions, the
    #: queue has spilled back into the junction upstream.
    upstream_gap_m: float | None = None
    #: Length of the approach, metres.
    length_m: float = 0.0
    #: Lanes obstructed by an incident, of how many.
    blocked_lanes: int = 0
    lane_count: int = 0

    @property
    def partially_blocked(self) -> bool:
        """Some lanes blocked, at least one open: trapped vehicles can
        squeeze past, slowly."""
        return 0 < self.blocked_lanes < self.lane_count

    @property
    def congestion(self) -> float:
        """How full this approach is, in [0, 1].

        Blends the measured occupancy with a density estimate from the
        vehicle count, because occupancy alone under-reads a short queue
        of long vehicles and density alone over-reads an empty approach
        with one lorry on it.  Taking the larger of the two is the
        conservative choice: a junction should believe an approach is busy
        rather than assume it is clear.
        """
        density = min(1.0, self.queued_count / 12.0) if self.queued_count else 0.0
        return max(0.0, min(1.0, max(self.occupancy, density)))


    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_count": self.vehicle_count,
            "queue_length": self.queue_length,
            "queued_count": self.queued_count,
            "occupancy": round(self.occupancy, 3),
            "mean_speed": round(self.mean_speed, 2),
            "max_waiting_time": round(self.max_waiting_time, 1),
            "queue_length_m": round(self.queue_length_m, 1),
            "source": self.source.value,
            "confidence": self.confidence,
            "age_s": round(self.age_s, 2),
            "from_camera": self.from_camera,
        }


@dataclass
class JunctionObservation:
    """The complete observation for one junction at one instant.

    This is the object an agent decides on.  It is deliberately a plain
    data structure with no behaviour beyond serialisation, so a recorded
    observation can be replayed into the agent and must produce the same
    decision.
    """

    junction_id: str
    timestamp: datetime
    approaches: dict[str, ApproachObservation]
    emergency_vehicle: EmergencyVehicle | None = None
    incident: Incident | None = None
    confidence: float | None = None
    source: Source = Source.SIMULATED
    sim_time: float = 0.0
    vehicles_in_network: int = 0
    notes: list[str] = field(default_factory=list)

    def approach(self, direction: str) -> ApproachObservation:
        return self.approaches.get(direction) or ApproachObservation(direction)

    def total_queue(self) -> int:
        return sum(a.queued_count for a in self.approaches.values())

    def total_vehicles(self) -> int:
        return sum(a.vehicle_count for a in self.approaches.values())


    def incident_for(self, direction: str) -> bool:
        """True if the active incident blocks this approach."""
        incident = self.incident
        if incident is None:
            return False
        if not incident.is_active(datetime.now(IST)):
            return False
        if incident.approach is None:
            return True
        return incident.approach == direction

    def emergency_for(self, direction: str) -> bool:
        vehicle = self.emergency_vehicle
        if vehicle is None:
            return False
        if not vehicle.approach:
            return True
        return vehicle.approach == direction

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "timestamp": self.timestamp.isoformat(),
            "sim_time": round(self.sim_time, 2),
            "source": self.source.value,
            "approaches": {
                direction: observation.to_dict()
                for direction, observation in self.approaches.items()
            },
            "emergency_vehicle": (
                self.emergency_vehicle.to_dict()
                if self.emergency_vehicle
                else None
            ),
            "incident": self.incident.to_dict() if self.incident else None,
            "confidence": self.confidence,
            "vehicles_in_network": self.vehicles_in_network,
            "notes": list(self.notes),
        }


class ObservationNormaliser:
    """Builds :class:`JunctionObservation` objects from simulator readings.

    Camera observations are merged in afterwards by
    :meth:`apply_camera`, which only ever touches the one junction the
    operator assigned the camera to.
    """

    def __init__(self, max_age_s: float = 5.0):
        self.max_age_s = max_age_s

    def from_simulator(
        self,
        junction_id: str,
        approaches: dict[str, Any],
        signal_reading: Any | None = None,
        *,
        sim_time: float = 0.0,
        vehicles_in_network: int = 0,
        emergency_vehicle: EmergencyVehicle | None = None,
        incident: Incident | None = None,
    ) -> JunctionObservation:
        now = datetime.now(IST)
        normalised: dict[str, ApproachObservation] = {}

        for direction, reading in approaches.items():
            normalised[direction] = ApproachObservation(
                direction=direction,
                vehicle_count=int(getattr(reading, "vehicle_count", 0)),
                queue_length=float(getattr(reading, "queued_count", 0)),
                queued_count=int(getattr(reading, "queued_count", 0)),
                occupancy=float(getattr(reading, "occupancy", 0.0)),
                mean_speed=float(getattr(reading, "mean_speed", 0.0)),
                max_waiting_time=float(
                    getattr(reading, "max_waiting_time", 0.0)
                ),
                queue_length_m=float(
                    getattr(reading, "queue_length_m", 0.0)
                ),
                source=Source.SIMULATED,
                confidence=None,
                updated_at=now,
                age_s=0.0,
                trapped_count=int(getattr(reading, "trapped_count", 0) or 0),
                class_counts=dict(getattr(reading, "class_counts", {}) or {}),
                upstream_gap_m=getattr(reading, "upstream_gap_m", None),
                length_m=float(getattr(reading, "length_m", 0.0) or 0.0),
                blocked_lanes=int(getattr(reading, "blocked_lanes", 0) or 0),
                lane_count=int(getattr(reading, "lane_count", 0) or 0),
            )

        notes: list[str] = []
        if signal_reading is not None:
            notes.append(
                f"signal {getattr(signal_reading, 'phase_index', -1)} "
                f"({getattr(signal_reading, 'phase_name', 'unknown')})"
            )

        return JunctionObservation(
            junction_id=junction_id,
            timestamp=now,
            approaches=normalised,
            emergency_vehicle=emergency_vehicle,
            incident=incident,
            source=Source.SIMULATED,
            sim_time=sim_time,
            vehicles_in_network=vehicles_in_network,
            notes=notes,
        )

    def apply_camera(
        self,
        observation: JunctionObservation,
        direction: str,
        count: int,
        confidence: float,
        *,
        blend_weight: float = 0.5,
        timestamp: datetime | None = None,
        queued: int | None = None,
        queue_length_m: float | None = None,
    ) -> None:
        """Blend a camera count into one approach of one junction.

        ``queued`` (vehicles the camera saw stopped) and ``queue_length_m``
        (how far back they reach, from a calibrated camera) are used when
        the camera knows them; otherwise every counted vehicle is taken as
        queued and each is allowed 7.5 m, as before.

        A camera sees vehicles and, across frames, whether they move; it
        cannot measure waiting time.  So only the count and queue are blended, and the
        result is labelled ``CAMERA_YOLO`` so the explanation says so.  The
        blend is weighted towards the simulator until camera counts are
        trusted: a single frame is a sample, not a measurement.
        """
        existing = observation.approaches.get(direction)
        if existing is None:
            existing = ApproachObservation(direction=direction)
            observation.approaches[direction] = existing

        weight = max(0.0, min(1.0, float(blend_weight)))
        blended_count = int(
            round((1 - weight) * existing.vehicle_count + weight * count)
        )
        camera_queue = count if queued is None else min(int(queued), count)
        blended_queue = int(
            round((1 - weight) * existing.queued_count + weight * camera_queue)
        )

        existing.vehicle_count = max(0, blended_count)
        existing.queued_count = max(0, blended_queue)
        existing.queue_length = float(existing.queued_count)
        if queue_length_m is not None:
            existing.queue_length_m = (
                (1 - weight) * existing.queue_length_m + weight * float(queue_length_m)
            )
        else:
            existing.queue_length_m = max(
                existing.queue_length_m, existing.queued_count * 7.5
            )
        existing.source = Source.CAMERA_YOLO
        existing.from_camera = True
        existing.confidence = float(confidence)
        existing.updated_at = timestamp or datetime.now(IST)
        existing.age_s = 0.0


# ---------------------------------------------------------------------------
# Convenience constructors used by the simulator and the scenario runner
# ---------------------------------------------------------------------------



def new_run_id() -> str:
    """Short, sortable identifier for one run of the application."""
    stamp = datetime.now(IST).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"
