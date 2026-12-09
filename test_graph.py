"""pytest suite. Run:  pytest -q   (real-data tests skip if the data is absent)."""

import glob
import json
import os
import random

import pytest
from exceptions import (
    StationNotFoundError,
    UnionFindIndexError,
    UnionFindTypeError,
    UnionFindValueError,
    WeightNotFoundError,
)
from graph import Graph
from station import Station
from unionfind import UnionFind

LINES_DIR = "/modules/cs940/cw1/lines"


def st(sid, lat, lon, zones="2"):
    return Station(sid, sid, [], zones, lat, lon)


@pytest.fixture
def g():
    """Short route A-B-C (line x), long detour A-D-E-C (line y), isolated Z."""
    graph = Graph()
    for s in [
        st("A", 0, 0),
        st("B", 0, 1),
        st("C", 0, 2),
        st("D", 1, 0),
        st("E", 1, 2),
        st("Z", 5, 5, "1+2"),
    ]:
        graph.add_station(s)
    for a, b, line in [
        ("A", "B", "x"),
        ("B", "C", "x"),
        ("A", "D", "y"),
        ("D", "E", "y"),
        ("E", "C", "y"),
    ]:
        graph.add_edge(a, b, line)
        graph.add_edge(b, a, line)
    return graph


def route(result):
    return result["route"]


class TestBasics:
    def test_weight_is_haversine(self, g):
        assert g.weight("A", "B") == pytest.approx(111.19, rel=1e-3)

    def test_neighbours(self, g):
        assert g.neighbours("A") == {("B", "x"), ("D", "y")}

    def test_len_contains_repr(self, g):
        assert len(g) == 6 and "A" in g and "Q" not in g
        assert "6" in repr(g)

    def test_duplicate_edges_idempotent(self, g):
        before = g.num_connections
        g.add_edge("A", "B", "x")
        assert g.num_connections == before

    def test_two_lines_same_pair(self, g):
        g.add_edge("A", "B", "y")
        assert g.neighbours("A") >= {("B", "x"), ("B", "y")}
        assert g.num_station_pairs < g.num_connections

    def test_unknown_station(self, g):
        with pytest.raises(StationNotFoundError):
            g.neighbours("nope")
        with pytest.raises(WeightNotFoundError):
            g.weight("A", "C")  # no direct connection


class TestRegressions:
    """Each of these failed before the fixes in graph.py."""

    def test_repr_shows_numbers_not_bound_method(self, g):
        assert "bound method" not in repr(g)
        assert str(g.num_connections) in repr(g)

    @pytest.mark.parametrize("args", [("A", "C"), ("A", "A"), ("A", "Z")])
    @pytest.mark.parametrize("heuristic", [False, True])
    def test_result_keys_are_always_route_and_h_pops(self, g, args, heuristic):
        assert set(g.shortest_path(*args, use_heuristic=heuristic)) == {
            "route",
            "h_pops",
        }

    def test_edges_only_added_after_all_stops_loaded(self, tmp_path):
        stop = lambda i: {
            "id": i,
            "name": i,
            "lat": 51.5,
            "lon": -0.1,
            "zone": "1",
            "lines": [],
        }
        p = tmp_path / "l.json"
        p.write_text(
            json.dumps(
                {
                    "lineId": "l",
                    "stopPointSequences": [{"stopPoint": [stop("X"), stop("Y")]}],
                }
            )
        )
        graph = Graph()
        graph.load_line(str(p))  # used to raise StationNotFoundError
        assert graph.neighbours("X") == {("Y", "l")}


class TestShortestPath:
    @pytest.mark.parametrize("heuristic", [False, True])
    def test_basic(self, g, heuristic):
        assert route(g.shortest_path("A", "C", use_heuristic=heuristic)) == [
            "A",
            "B",
            "C",
        ]

    def test_same_station(self, g):
        assert g.shortest_path("A", "A") == {"route": ["A"], "h_pops": 0}

    def test_unreachable(self, g):
        assert route(g.shortest_path("A", "Z")) == []

    def test_unknown_endpoint(self, g):
        with pytest.raises(StationNotFoundError):
            g.shortest_path("A", "nope")
        with pytest.raises(StationNotFoundError):
            g.shortest_path("nope", "A")

    def test_route_cost(self, g):
        assert g.route_cost(["A", "B", "C"]) == pytest.approx(2 * g.weight("A", "B"))


class TestConstraints:
    def test_avoid_station_with_duplicates(self, g):
        assert route(g.shortest_path_avoiding_stations("A", "C", ["B", "B"])) == [
            "A",
            "D",
            "E",
            "C",
        ]

    def test_avoid_endpoint(self, g):
        assert g.shortest_path_avoiding_stations("A", "C", ["C"]) == {
            "route": [],
            "h_pops": 0,
        }

    def test_avoid_line_keeps_station_usable(self, g):
        g.add_edge("B", "E", "z")  # B reachable via x, leave B via z
        g.add_edge("E", "B", "z")
        assert route(g.shortest_path_avoiding_lines("A", "C", ["y"])) == ["A", "B", "C"]
        assert route(g.shortest_path_avoiding_lines("A", "C", ["x"])) == [
            "A",
            "D",
            "E",
            "C",
        ]

    def test_avoid_all_lines(self, g):
        assert route(g.shortest_path_avoiding_lines("A", "C", ["x", "y"])) == []

    @pytest.mark.parametrize("section", [("A", "B"), ("B", "A")])
    def test_section_blocked_both_directions(self, g, section):
        assert route(g.shortest_path_avoiding_sections("A", "C", [section])) == [
            "A",
            "D",
            "E",
            "C",
        ]
        assert route(g.shortest_path_avoiding_sections("C", "A", [section])) == [
            "C",
            "E",
            "D",
            "A",
        ]

    def test_zone_one(self, g):
        assert route(g.shortest_path_avoiding_zone_one("A", "C")) == ["A", "B", "C"]
        assert route(g.shortest_path_avoiding_zone_one("A", "Z")) == []

    def test_same_station_excluded_or_not(self, g):
        assert route(g.shortest_path_avoiding_stations("A", "A", [])) == ["A"]
        assert route(g.shortest_path_avoiding_stations("A", "A", ["A"])) == []

    def test_empty_exclusions_equal_unrestricted(self, g):
        assert g.shortest_path_avoiding_stations("A", "C", []) == g.shortest_path(
            "A", "C"
        )

    def test_graph_unchanged(self, g):
        snap = {s: g.neighbours(s) for s in "ABCDEZ"}
        g.shortest_path_avoiding_stations("A", "C", ["B"])
        g.shortest_path_avoiding_lines("A", "C", ["x"])
        g.shortest_path_avoiding_sections("A", "C", [("A", "B")])
        g.shortest_path_avoiding_zone_one("A", "C")
        assert snap == {s: g.neighbours(s) for s in "ABCDEZ"}


class TestMST:
    def test_forest_drops_longest_cycle_edge(self, g):
        tree = g.minimum_spanning_tree()
        assert len(tree) == len(g) - 2  # Z isolated -> 2 components
        assert ("D", "E") not in {(u, v) for u, v, _ in tree}

    def test_graph_unchanged(self, g):
        before = g.num_connections
        g.minimum_spanning_tree()
        assert g.num_connections == before


class TestUnionFind:
    def test_basic(self):
        uf = UnionFind(5)
        assert uf.union(0, 1) and not uf.union(1, 0)
        assert uf.find(0) == uf.find(1) != uf.find(2)
        assert uf.components == 4

    @pytest.mark.parametrize("bad", ["3", 2.5, True, None])
    def test_size_wrong_type(self, bad):
        with pytest.raises(UnionFindTypeError):
            UnionFind(bad)

    def test_size_negative(self):
        with pytest.raises(UnionFindValueError):
            UnionFind(-1)

    @pytest.mark.parametrize("bad", [3, -1])
    def test_bad_index(self, bad):
        with pytest.raises(UnionFindIndexError):
            UnionFind(3).find(bad)

    def test_empty(self):
        assert UnionFind(0).components == 0


class TestLoadLine:
    def test_load_synthetic_file(self, tmp_path):
        def stop(i, lat):
            return {
                "id": i,
                "name": i,
                "lat": lat,
                "lon": 0.0,
                "zone": "1+2",
                "lines": [{"id": "demo"}],
            }

        data = {
            "lineId": "demo",
            "stopPointSequences": [
                {
                    "stopPoint": [
                        stop("P", 51.0),
                        stop("Q", 51.1),
                        stop("Q", 51.1),
                        stop("R", 51.2),
                    ]
                },
                {"stopPoint": [stop("R", 51.2), stop("Q", 51.1)]},
            ],
        }
        p = tmp_path / "demo.json"
        p.write_text(json.dumps(data))
        graph = Graph()
        graph.load_line(str(p))
        assert len(graph) == 3
        assert graph.neighbours("P") == {("Q", "demo")}
        assert graph.neighbours("Q") == {("R", "demo")}  # self-loop ignored
        assert graph.neighbours("R") == {("Q", "demo")}

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            Graph().load_line("does_not_exist.json")


# ---------- randomised cross-checks ----------
def random_graph(seed, n=30):
    rng = random.Random(seed)
    graph = Graph()
    ids = [f"S{i:02}" for i in range(n)]
    for sid in ids:
        graph.add_station(st(sid, rng.uniform(51, 52), rng.uniform(-1, 0)))
    for i in range(1, n):
        j = rng.randrange(i)
        for a, b in ((ids[i], ids[j]), (ids[j], ids[i])):
            graph.add_edge(a, b, "l")
    for _ in range(n):
        a, b = rng.sample(ids, 2)
        graph.add_edge(a, b, "m")
        graph.add_edge(b, a, "m")
    return graph, ids


@pytest.mark.parametrize("seed", range(10))
def test_astar_matches_dijkstra(seed):
    graph, ids = random_graph(seed)
    for a in ids[:8]:
        for b in ids[-8:]:
            plain = graph.route_cost(graph.shortest_path(a, b)["route"])
            guided = graph.route_cost(
                graph.shortest_path(a, b, use_heuristic=True)["route"]
            )
            assert guided == pytest.approx(plain)


@pytest.mark.parametrize("seed", range(10))
def test_mst_matches_prim(seed):
    graph, ids = random_graph(seed)
    tree = graph.minimum_spanning_tree()
    assert len(tree) == len(ids) - 1
    in_tree, total = {ids[0]}, 0.0
    while len(in_tree) < len(ids):
        w, v = min(
            (graph.weight(u, x), x)
            for u in in_tree
            for x, _ in graph.neighbours(u)
            if x not in in_tree
        )
        in_tree.add(v)
        total += w
    assert sum(w for *_, w in tree) == pytest.approx(total)


@pytest.mark.parametrize("seed", range(5))
def test_constrained_matches_bruteforce_filter(seed):
    """Avoiding stations must equal Dijkstra on an explicitly filtered copy."""
    graph, ids = random_graph(seed)
    rng = random.Random(seed)
    banned = set(rng.sample(ids[1:-1], 5))
    sub = Graph()
    for s in graph.iter_stations():
        if s.station_id not in banned:
            sub.add_station(s)
    for u, v, _, lines in graph.edges():
        if u not in banned and v not in banned:
            for line in lines:
                sub.add_edge(u, v, line)
    a, b = ids[0], ids[-1]
    got = graph.shortest_path_avoiding_stations(a, b, banned)["route"]
    want = sub.shortest_path(a, b)["route"]
    assert graph.route_cost(got) == pytest.approx(sub.route_cost(want))


# ---------- real data (skipped when not on DCS) ----------
@pytest.fixture(scope="module")
def tube():
    files = sorted(glob.glob(os.path.join(LINES_DIR, "*.json")))
    if not files:
        pytest.skip("line data not available")
    graph = Graph()
    for p in files:
        graph.load_line(p)
    return graph


def test_station_count(tube):
    assert len(tube) == 272


def test_mst_has_v_minus_1_edges(tube):
    assert len(tube.minimum_spanning_tree()) == len(tube) - 1


def test_astar_equals_dijkstra_on_real_data(tube):
    rng = random.Random(0)
    ids = [s.station_id for s in tube.iter_stations()]
    for _ in range(100):
        a, b = rng.sample(ids, 2)
        plain, guided = (
            tube.shortest_path(a, b),
            tube.shortest_path(a, b, use_heuristic=True),
        )
        assert tube.route_cost(plain["route"]) == pytest.approx(
            tube.route_cost(guided["route"])
        )
        assert guided["h_pops"] <= len(tube)
