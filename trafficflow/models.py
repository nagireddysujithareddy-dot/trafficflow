"""Domain model.

OOP concepts: abstraction (RoadSegment is an ABC), inheritance (three road types),
polymorphism (each overrides capacity_per_lane), encapsulation (private attribute
behind a validated property), multiple inheritance (mixin), operator overloading,
class/static methods, dataclasses and enums.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import IntEnum

from .exceptions import ValidationError


class CongestionLevel(IntEnum):
    """Congestion class from the volume/capacity (v/c) ratio."""

    LOW = 0
    MODERATE = 1
    HIGH = 2
    SEVERE = 3

    @classmethod
    def from_ratio(cls, ratio: float) -> "CongestionLevel":
        # Cut-offs chosen for this project; see section 5 of the report.
        if ratio < 0.50:
            return cls.LOW
        if ratio < 0.75:
            return cls.MODERATE
        if ratio < 0.95:
            return cls.HIGH
        return cls.SEVERE

    @property
    def label(self) -> str:
        return self.name.title()


class JsonMixin:
    """Mixin: gives any class that defines to_dict() a to_json() method."""

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


class RoadSegment(JsonMixin, ABC):
    """Abstract road. It cannot be instantiated; concrete road types extend it."""

    registry: dict = {}
    road_type = "abstract"

    def __init_subclass__(cls, **kwargs):
        # Every subclass registers itself, so create() needs no if/elif chain.
        super().__init_subclass__(**kwargs)
        RoadSegment.registry[cls.road_type] = cls

    def __init__(self, segment_id: str, name: str, lanes: int, length_km: float):
        self.segment_id = segment_id
        self.name = name
        self.lanes = lanes  # goes through the property setter below
        self.length_km = length_km

    @property
    def lanes(self) -> int:
        return self.__lanes

    @lanes.setter
    def lanes(self, value: int):
        if not isinstance(value, int) or not 1 <= value <= 8:
            raise ValidationError(f"lanes must be a whole number from 1 to 8, got {value!r}")
        self.__lanes = value

    @property
    @abstractmethod
    def capacity_per_lane(self) -> int:
        """Vehicles per hour that one lane can carry."""

    @property
    @abstractmethod
    def free_flow_speed(self) -> float:
        """Speed in km/h on an empty road."""

    @property
    def capacity(self) -> int:
        return self.lanes * self.capacity_per_lane

    def expected_speed(self, vc_ratio: float) -> float:
        """Speed from a BPR-type curve: t = t0 * (1 + (v/c)^4).

        The classic coefficient 0.15 hardly slows traffic at capacity. A coefficient of 1
        halves the speed at capacity, as in Greenshields' traffic flow model.
        """
        return self.free_flow_speed / (1 + vc_ratio**4)

    def usable_capacity(self, rain_mm: float = 0.0, incident_severity: int = 0) -> float:
        """Capacity left after rain and incidents (severity 0 to 3) reduce it."""
        incident_factor = 1 - 0.12 * incident_severity
        rain_factor = 1 - min(0.20, 0.015 * rain_mm)
        return self.capacity * incident_factor * rain_factor

    @classmethod
    def create(cls, road_type: str, **kwargs) -> "RoadSegment":
        """Factory: build the right subclass from its name."""
        try:
            return cls.registry[road_type](**kwargs)
        except KeyError:
            raise ValidationError(f"unknown road type: {road_type!r}") from None

    def to_dict(self) -> dict:
        return {
            "segment_id": self.segment_id,
            "name": self.name,
            "road_type": self.road_type,
            "lanes": self.lanes,
            "length_km": self.length_km,
            "capacity": self.capacity,
            "free_flow_speed": self.free_flow_speed,
        }

    def __eq__(self, other):
        return isinstance(other, RoadSegment) and self.segment_id == other.segment_id

    def __hash__(self):
        return hash(self.segment_id)

    def __lt__(self, other):  # lets sorted() order roads by capacity
        return self.capacity < other.capacity

    def __repr__(self):
        return f"{type(self).__name__}({self.segment_id!r}, lanes={self.lanes})"


class Highway(RoadSegment):
    road_type = "highway"
    capacity_per_lane = 2000
    free_flow_speed = 90.0


class ArterialRoad(RoadSegment):
    road_type = "arterial"
    capacity_per_lane = 1100
    free_flow_speed = 60.0


class CityStreet(RoadSegment):
    road_type = "street"
    capacity_per_lane = 700
    free_flow_speed = 40.0


@dataclass(frozen=True, slots=True)
class TrafficReading(JsonMixin):
    """One hourly sensor record. Immutable and validated on creation."""

    segment_id: str
    timestamp: datetime
    volume: int
    speed: float
    vc_ratio: float

    def __post_init__(self):
        if self.volume < 0 or self.speed < 0 or self.vc_ratio < 0:
            raise ValidationError(f"negative value in reading for {self.segment_id}")

    @property
    def level(self) -> CongestionLevel:
        return CongestionLevel.from_ratio(self.vc_ratio)

    def to_dict(self) -> dict:
        return asdict(self) | {"level": int(self.level)}


def default_network() -> list[RoadSegment]:
    """The fictional eight-road city used by the simulator."""
    rows = [
        ("S01", "Ring Road North", "highway", 3, 6.2),
        ("S02", "Ring Road South", "highway", 3, 5.8),
        ("S03", "Airport Expressway", "highway", 4, 12.5),
        ("S04", "Station Road", "arterial", 2, 3.1),
        ("S05", "Tech Park Avenue", "arterial", 3, 4.4),
        ("S06", "University Road", "arterial", 2, 2.7),
        ("S07", "Market Street", "street", 2, 1.3),
        ("S08", "Temple Street", "street", 1, 0.9),
    ]
    keys = ("segment_id", "name", "road_type", "lanes", "length_km")
    return [RoadSegment.create(**dict(zip(keys, row))) for row in rows]
