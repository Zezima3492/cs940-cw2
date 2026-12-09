from dataclasses import dataclass, field


@dataclass(slots=True)
class Connection:
    """Data stored for a directed pair of stations."""

    weight: float
    lines: set[str] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class Constraints:
    """Constraints for the query which isn't stored in the graph."""

    stations: frozenset[str] = frozenset()
    lines: frozenset[str] = frozenset()
    sections: frozenset[tuple[str, str]] = (
        frozenset()
    )  # tuple preferable over list as its immutable

    def allows(self, u: str, v: str, conn: Connection) -> bool:
        return (
            v not in self.stations
            and (u, v) not in self.sections
            and not conn.lines <= self.lines
        )
