import heapq
import json
import math
from collections.abc import Iterable, Iterator
from itertools import pairwise
from pathlib import Path

from exceptions import StationNotFoundError, WeightNotFoundError
from helpers import Connection, Constraints
from station import Station
from unionfind import UnionFind


class Graph:
    """Weighted directed graph of TFL network"""

    def __init__(self) -> None:
        self.stations: dict[str, Station] = {}
        self.adjacency: dict[str, dict[str, Connection]] = {}

    def add_station(self, station: Station) -> None:
        """Add a station to the graph. If the station already exists, its considered to be a no-op."""
        self.stations.setdefault(station.station_id, station)
        self.adjacency.setdefault(station.station_id, {})

    def add_edge(self, from_id: str, to_id: str, line_id: str) -> None:
        """add a directed connection from the from_id station to the to_id station, with the given line_id."""
        src, dest = self.station(from_id), self.station(to_id)
        conn = self.adjacency[from_id].get(to_id)
        if conn is None:
            conn = self.adjacency[from_id][to_id] = Connection(src.distance_to(dest))
        conn.lines.add(line_id)

    def load_line(self, path: str) -> None:
        """Load a line from the JSON files provided. Add its stations and consecutive stop edges"""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        default_line = data.get("lineId") or Path(path).stem
        for seq in data["stopPointSequences"]:
            line_id = seq.get("lineId") or default_line
            stops = seq["stopPoint"]
            for stop in stops:
                if stop["id"] not in self:
                    self.add_station(
                        Station(
                            stop["id"],
                            stop["name"],
                            stop.get("lines", []),
                            stop.get("zone", ""),
                            stop["lat"],
                            stop["lon"],
                        )
                    )
                for a, b in pairwise(stops):
                    if a["id"] != b["id"]:  # self loop
                        self.add_edge(a["id"], b["id"], line_id)

    def station(self, station_id: str) -> Station:
        """Return the station with the given id"""
        try:
            return self.stations[station_id]
        except KeyError:
            raise StationNotFoundError(station_id) from None

    def stations(self) -> Iterator[Station]:
        """Return an iterator over all stations in the graph"""
        return iter(self.stations.values())

    def edges(self) -> Iterator[tuple[str, str, float, frozenset[str]]]:
        """Return an iterator over all edges in the graph."""
        for u, neighbours in self.adjacency.items():
            for v, conn in neighbours.items():
                yield u, v, conn.weight, frozenset(conn.lines)
                # using a generator here produces the edge on demand instead of a full copy of each edge

    def neighbours(self, station_id: str) -> set[tuple[str, str]]:
        """Outgoing pairs of a station"""
        self.station(station_id)
        return {
            (v, line) for v, c in self.adjacency[station_id].items() for line in c.lines
        }

    def weight(self, from_id: str, to_id: str) -> float:
        """Weight (in km) of the connection"""
        try:
            return self.adjacency[from_id][to_id].weight
        except KeyError:
            raise WeightNotFoundError(from_id, to_id) from None

    def num_connections(self) -> int:
        """Return the number of connections in the graph"""
        return sum(
            len(c.lines)
            for neighbours in self.adjacency.values()
            for c in neighbours.values()
        )

    def num_station_pairs(self) -> int:
        """directed connections counted as distinct pairs"""
        return sum(len(neighbours) for neighbours in self.adjacency.values())

    # other magic methods
    def __contains__(self, station_id: str) -> bool:
        return station_id in self.stations

    def __len__(self) -> int:
        return len(self.stations)

    def __repr__(self) -> str:
        return f"Graph({len(self)} stations, {self.num_connections} connections)"

    # search
    PathResult = dict[str, list[str] | float]

    def shortest_path(
        self, source: str, dest: str, use_heuristic: bool = False
    ) -> PathResult:
        """Min cost route (Dijkstra or A* if 'use_heuristic' is True) from source to dest."""
        return self.search(source, dest, use_heuristic=use_heuristic)

    def search(
        self,
        source: str,
        dest: str,
        use_heuristic: bool = False,
        constraints: Constraints | None = None,
    ) -> PathResult:
        """Shared core of every search, with a priority of g + h (h = 0 for Dijkstra, h = heuristic for A*)."""
        self.station(source)
        goal = self.station(dest)
        blocked = constraints or Constraints()

        if source in blocked.stations or dest in blocked.stations:
            return {"route": [], "h_pops": 0}
        if source == dest:
            return {"route": [source], "h_pops": 0}

        def heuristic(station_id: str) -> float:
            if use_heuristic:
                return self.station(station_id).distance_to(goal)
            return 0.0

        dist: dict[str, float] = {source: 0.0}
        prev: dict[str, str] = {}
        heap: list[tuple[float, str]] = [(heuristic(source), source)]
        settled: set[str] = set()
        pops = 0

        while heap:
            _, u = heapq.heappop(heap)
            if u in settled:  # stale duplicate
                continue
            settled.add(u)
            pops += 1
            if u == dest:
                return {"route:": self.reconstruct(prev, source, dest), "h_pops": pops}
            for v, conn in self.adjacency[u].items():
                if v in settled or not blocked.allows(u, v, conn):
                    continue
                alt = dist[u] + conn.weight
                if alt < dist.get(v, math.inf):
                    dist[v], prev[v] = alt, u
                    heapq.heappush(heap, (alt + heuristic(v), v))
        return {"route": [], "h_pops": pops}

    @staticmethod
    def reconstruct(prev: dict[str, str], source: str, dest: str) -> list[str]:
        """Walk links back from dest and then reverse"""
        route = [dest]
        while route[-1] != source:
            route.append(prev[route[-1]])
        return route[::-1]

    def route_cost(self, route: list[str]) -> float:
        """Sum of conn weights along a route"""
        return sum(self.weight(a, b) for a, b in pairwise(route))

    # constrained search methods
    def shortest_path_avoiding_stations(
        self,
        source: str,
        dest: str,
        station_ids: Iterable[str],
        use_heuristic: bool = False,
    ) -> PathResult:
        """Route visiting none of the station_ids"""
        return self.search(
            source,
            dest,
            use_heuristic=use_heuristic,
            constraints=Constraints(stations=frozenset(station_ids)),
        )

    def shortest_path_avoiding_zone_one(
        self, source: str, dest: str, use_heuristic: bool = False
    ) -> PathResult:
        """Route visiting none of the zone 1 stations"""
        zone_one_stations = frozenset(
            s.station_id for s in self.stations.values() if s.zone == "1"
        )
        return self.search(
            source,
            dest,
            use_heuristic=use_heuristic,
            constraints=Constraints(stations=zone_one_stations),
        )

    def shortest_path_avoiding_lines(
        self,
        source: str,
        dest: str,
        line_ids: Iterable[str],
        use_heuristic: bool = False,
    ) -> PathResult:
        """Route using none of the line_ids"""
        return self.search(
            source,
            dest,
            use_heuristic=use_heuristic,
            constraints=Constraints(lines=frozenset(line_ids)),
        )

    def shortest_path_avoiding_sections(
        self,
        source: str,
        dest: str,
        sections: Iterable[tuple[str, str]],
        use_heuristic: bool = False,
    ) -> PathResult:
        """Route using none of the sections"""
        both_ways = frozenset(p for a, b in sections for p in ((a, b), (b, a)))
        return self.search(
            source,
            dest,
            use_heuristic=use_heuristic,
            constraints=Constraints(sections=both_ways),
        )

    # mst
    def minimum_spanning_tree(self) -> set[tuple[str, str, float]]:
        """Kruskals algorithm on the undirected version of the graph."""
        index = {station_id: i for i, station_id in enumerate(self.stations)}
        undirected = {(min(u, v), max(u, v)): w for u, v, w, _ in self.edges()}
        uf = UnionFind(len(index))
        tree: set[tuple[str, str, float]] = set()
        for weight, u, v in sorted((w, u, v) for (u, v), w in undirected.items()):
            if uf.union(index[u], index[v]):
                tree.add((u, v, weight))
                if uf.components == 1:
                    break
        return tree
