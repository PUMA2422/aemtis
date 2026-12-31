"""Neighbour coordination.

The three junctions are driven by three independent agents, so without this
module they would each optimise their own corner of the corridor and
happily pour traffic into a neighbour that has nowhere to put it.

Coordination here is a small, inspectable exchange of summaries rather than
a shared global policy:

* each agent publishes a :class:`~controller.decision_policy.NeighbourReport`
  once per cycle (queue counts, congestion ratios, whether it is releasing
  traffic towards this junction);
* each agent reads its neighbours' reports when it scores a stage;
* a report changes a decision only through two bounded terms in
  :mod:`controller.decision_policy`, both written into the explanation:
  the downstream penalty (don't feed a congested neighbour) and the
  blocked-exit adjustment (don't count queued vehicles that cannot leave).

Which neighbour, and which of its approaches, a movement feeds comes from
the registry (``neighbours.<id>.via_approach``) and the movement's turn --
never from approach names alone.

That is enough to demonstrate the research claim -- neighbour information
can affect a decision -- without claiming multi-agent reinforcement
learning, which is not implemented.

There is no hard "gate" that forbids a stage: the traffic engine already
refuses to let a vehicle enter a junction it cannot clear, and the
blocked-exit term stops the controller wasting green on such vehicles.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from controller.decision_policy import NeighbourReport
from controller.observation import IST

LOGGER = logging.getLogger(__name__)


@dataclass
class CoordinationEvent:
    """One recorded coordination influence, for the log and the GUI."""

    at: datetime
    sim_time: float
    source_junction: str
    target_junction: str
    kind: str
    detail: str
    magnitude: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "at": self.at.isoformat(),
            "sim_time": round(self.sim_time, 2),
            "source_junction": self.source_junction,
            "target_junction": self.target_junction,
            "kind": self.kind,
            "detail": self.detail,
            "magnitude": round(self.magnitude, 2),
        }


@dataclass
class CoordinationConfig:
    """Tuning for the exchange layer.  (The scoring thresholds live in
    :class:`controller.decision_policy.PolicyConfig`.)"""

    #: A neighbour report older than this is ignored.
    max_report_age_s: float = 10.0


class Coordinator:
    """Holds the latest neighbour reports and the coordination log."""

    def __init__(self, config: CoordinationConfig | None = None):
        self.config = config or CoordinationConfig()
        self._reports: dict[str, NeighbourReport] = {}
        self._published_at: dict[str, datetime] = {}
        self.events: list[CoordinationEvent] = []
        #: Cap the in-memory log; older entries are already in the run log.
        self.max_events = 2000

    # -- exchange --------------------------------------------------------

    def publish(self, report: NeighbourReport) -> None:
        self._reports[report.junction_id] = report
        self._published_at[report.junction_id] = datetime.now(IST)

    def latest(self) -> list[NeighbourReport]:
        """Every junction's most recent report (for display)."""
        return list(self._reports.values())

    def reports_for(self, junction_id: str, neighbour_ids: list[str]) -> list[NeighbourReport]:
        """Return the current reports of this junction's neighbours."""
        now = datetime.now(IST)
        fresh: list[NeighbourReport] = []
        for neighbour_id in neighbour_ids:
            report = self._reports.get(neighbour_id)
            if report is None:
                continue
            published = self._published_at.get(neighbour_id)
            if published is not None:
                age = (now - published).total_seconds()
                # A stale report is worse than none: it describes traffic
                # that has already moved.
                if age > self.config.max_report_age_s:
                    continue
            fresh.append(report)
        return fresh

    # -- recording -------------------------------------------------------

    def record_influence(
        self,
        target_junction: str,
        neighbour: NeighbourReport,
        approach: str,
        penalty: float,
        sim_time: float,
    ) -> None:
        """Log that a neighbour changed this junction's scoring."""
        if penalty <= 0:
            return
        event = CoordinationEvent(
            at=datetime.now(IST),
            sim_time=sim_time,
            source_junction=neighbour.junction_id,
            target_junction=target_junction,
            kind="downstream_penalty",
            detail=(
                f"{neighbour.junction_id} {approach} approach congested "
                f"(queue {neighbour.queue_on(approach)}, "
                f"congestion {neighbour.congestion_on(approach):.2f}); "
                f"penalty {penalty:.0f} applied at {target_junction}"
            ),
            magnitude=penalty,
        )
        self.events.append(event)
        if len(self.events) > self.max_events:
            del self.events[: len(self.events) - self.max_events]


    def summary(self) -> dict[str, object]:
        """Compact description of the coordination state, for the GUI."""
        return {
            "reports": {
                junction_id: report.to_dict()
                for junction_id, report in self._reports.items()
            },
            "influences": len(self.events),
        }

    def reset(self) -> None:
        self._reports.clear()
        self._published_at.clear()
        self.events.clear()



