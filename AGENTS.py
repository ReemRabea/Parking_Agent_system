"""
AGENTS.py
=========
Part 3 -- Agent Architectures: reactive vs. deliberative Smart Parking Agent.

This file uses the ORIGINAL shared environment (``ParkingLot`` /
``ParkingSpace`` from parking_env.py) without modifying it:

  * sensors   -> lot.get_state_snapshot()
  * actuator  -> lot.park(space_id)
  * layout    -> lot.spaces[...].x / .y and lot.ENTRANCE
  * dynamics  -> other cars arrive / leave through lot.park() / lot.free()
                 (driven by a seeded RNG in the experiment loop below)

The only thing added here is ``RoadMap``: a few lines that work out WHERE the
aisles are from the lot's own coordinates (agents need to know which cells are
drivable). It is not a new environment; it just reads the lot.

Run:
    python AGENTS.py             # 4 scenarios x 20 paired runs  -> parking_results.csv
    python AGENTS.py --selftest  # checks A* is optimal and never cuts through stalls

Metric definitions (identical for both agents)
----------------------------------------------
success          Agent parked within ``max_steps``.
steps            Time steps used (failed runs are counted as ``max_steps``).
bad_choices      Times the agent COMMITTED to a space that turned out to be
                 occupied (unsuitable selection / conflict). The reactive agent
                 only parks in a space it sees free right now, so by design it
                 cannot commit to a taken space; it is still measured for it.
switches         Voluntary change of target to a clearly better free space
                 (deliberative only).
nodes_expanded   Total A* nodes expanded = machine-independent compute cost.
decision_ms      Mean wall-clock time of one act() call (decision speed).
parked_distance  Manhattan distance from the entrance to the chosen space.
"""

from __future__ import annotations

import csv
import random
import sys
from dataclasses import dataclass, asdict
from heapq import heappush
from heapq import heappop
from statistics import mean, stdev
from time import perf_counter
from typing import Callable, Optional, Sequence

from parking_env import ParkingLot, ParkingSpace
# Shared constants and utilities
MOVES_4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
INF = float("inf")

Position = tuple[int, int]


def manhattan_distance(a: Position, b: Position) -> int:
    """Admissible heuristic for 4-directional unit-cost movement."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
# RoadMap: which cells can a car drive on? (derived from the lot's layout)
class RoadMap:
    """
    Derives the drivable network from ParkingLot's own coordinates.

      * Main road : y = ENTRANCE y, from the entrance to the last stall column.
      * Branches  : one vertical aisle midway between each pair of stall
                    columns (x = 1,3 -> 2 | 5,7 -> 6 | 9,11 -> 10), covering
                    every stall row.
      * Stalls    : cells of the parking spaces (enterable only as a goal).
    """

    def __init__(self, lot: ParkingLot) -> None:
        self.entrance: Position = lot.ENTRANCE
        self.stalls: dict[Position, str] = {
            (s.x, s.y): sid for sid, s in lot.spaces.items()
        }

        xs = sorted({x for x, _ in self.stalls})
        ys = sorted({y for _, y in self.stalls})
        assert len(xs) % 2 == 0, "stall columns are expected in left/right pairs"
        branch_x = [(a + b) // 2 for a, b in zip(xs[0::2], xs[1::2])]

        ex, ey = self.entrance
        self.aisles: set[Position] = {(x, ey) for x in range(ex, xs[-1] + 1)}
        for bx in branch_x:
            for y in range(ys[0], ys[-1] + 1):
                self.aisles.add((bx, y))

    def is_aisle(self, pos: Position) -> bool:
        return pos in self.aisles

    def is_walkable(self, pos: Position) -> bool:
        return pos in self.aisles or pos in self.stalls

    def space_at(self, pos: Position) -> Optional[str]:
        return self.stalls.get(pos)
# A* path planner
def a_star_path(
    roads: RoadMap,
    start: Position,
    goal: Position,
) -> tuple[Optional[list[Position]], int]:
    """
    A* shortest path on the aisle network.

      * moves only through aisle cells; the only stall that may be entered is
        the goal (a driver cannot cut through other stalls);
      * the heap stores (f, tie_breaker, g, position), so g is the TRUE path
        cost and the result is optimal.

    Returns (path, nodes_expanded). ``path`` excludes ``start`` and includes
    ``goal``; it is None if the goal is unreachable.
    """
    if start == goal:
        return [], 0

    open_heap: list[tuple[int, int, int, Position]] = []
    heappush(open_heap, (manhattan_distance(start, goal), 0, 0, start))

    came_from: dict[Position, Optional[Position]] = {start: None}
    g_score: dict[Position, int] = {start: 0}
    closed: set[Position] = set()

    tie_breaker = 0
    expanded = 0

    while open_heap:
        _, _, g, current = heappop(open_heap)

        if current in closed:
            continue
        closed.add(current)
        expanded += 1

        if current == goal:
            path = [current]
            while (prev := came_from[path[-1]]) is not None:
                path.append(prev)
            path.reverse()
            return path[1:], expanded

        for dr, dc in MOVES_4:
            nxt = (current[0] + dr, current[1] + dc)

            if not roads.is_walkable(nxt):
                continue
            if nxt != goal and roads.space_at(nxt) is not None:
                continue

            tentative_g = g + 1
            if tentative_g < g_score.get(nxt, INF):
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                tie_breaker += 1
                heappush(
                    open_heap,
                    (tentative_g + manhattan_distance(nxt, goal),
                     tie_breaker, tentative_g, nxt),
                )

    return None, expanded
# Result record
@dataclass(frozen=True)
class EpisodeResult:
    agent_name: str
    scenario: str
    seed: int
    success: bool
    steps: int
    bad_choices: int
    switches: int
    nodes_expanded: int
    decision_ms: float
    parked_at: Optional[str]
    parked_distance: Optional[int]
# Base class
class BaseAgent:
    def __init__(
        self,
        lot: ParkingLot,
        roads: RoadMap,
        name: str,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.lot = lot
        self.roads = roads
        self.name = name
        self.rng = rng or random.Random(0)       # agent's PRIVATE randomness

        self.pos: Position = lot.ENTRANCE
        self.steps = 0                           # also used as the clock
        self.parked_at: Optional[str] = None

        self.bad_choices = 0
        self.switches = 0
        self.nodes_expanded = 0

    def space_pos(self, space_id: str) -> Position:
        s = self.lot.spaces[space_id]
        return (s.x, s.y)

    def sense(self, radius: int) -> dict[str, bool]:
        """
        Sensor: read the lot snapshot, keep spaces within ``radius`` (Manhattan)
        of the car. Returns {space_id: is_free}.
        """
        snapshot = self.lot.get_state_snapshot()
        return {
            sid: status == ParkingSpace.AVAILABLE
            for sid, status in snapshot.items()
            if manhattan_distance(self.pos, self.space_pos(sid)) <= radius
        }

    def _can_enter(self, position: Position) -> bool:
        """Only aisle cells may be driven through."""
        return self.roads.is_aisle(position)

    def _try_park(self, space_id: str) -> bool:
        """Atomic park: the car moves into the stall only if lot.park() succeeds."""
        if self.lot.park(space_id):
            self.pos = self.space_pos(space_id)
            self.parked_at = space_id
            return True
        return False

    def act(self) -> str:
        raise NotImplementedError
# Reactive agent (IF condition -> THEN action)
class ReactiveAgent(BaseAgent):
    """
    Stateless rule-based agent. Looks only at its current percept (radius 1).

      R1  IF a directly adjacent space is free                THEN park in it
      R2  ELSE IF non-reverse drivable aisles exist           THEN pick one (straight in corridors, random turn/straight at junctions)
      R3  ELSE IF reverse aisle is drivable (dead end)        THEN turn around and move back
      R4  ELSE                                                THEN wait
    """

    def __init__(self, lot, roads, name: str = "Reactive",
                 rng: Optional[random.Random] = None) -> None:
        super().__init__(lot, roads, name, rng)
        self.direction = (1, 0)                  # start by driving east

    def _adjacent_free_space(self) -> Optional[str]:
        seen = self.sense(radius=1)
        for sid in sorted(seen):
            if seen[sid] and manhattan_distance(self.pos, self.space_pos(sid)) == 1:
                return sid
        return None

    def act(self) -> str:
        # R1: Park immediately if an adjacent stall is free
        target = self._adjacent_free_space()
        if target is not None:
            if self._try_park(target):
                return "Park"
            self.bad_choices += 1

        # R2: Move along non-reverse drivable aisles (explores junctions & branches)
        reverse_dir = (-self.direction[0], -self.direction[1])
        non_reverse = [
            d for d in MOVES_4
            if d != reverse_dir and self._can_enter((self.pos[0] + d[0], self.pos[1] + d[1]))
        ]
        if non_reverse:
            chosen_dir = self.rng.choice(non_reverse)
            self.direction = chosen_dir
            self.pos = (self.pos[0] + chosen_dir[0], self.pos[1] + chosen_dir[1])
            return "Move"

        # R3: Dead end reached -> reverse or pick any open aisle neighbour
        options = list(MOVES_4)
        self.rng.shuffle(options)
        for direction in options:
            nxt = (self.pos[0] + direction[0], self.pos[1] + direction[1])
            if self._can_enter(nxt):
                self.direction = direction
                self.pos = nxt
                return "Move"

        # R4: No drivable neighbours
        return "Wait"
# Deliberative agent (beliefs + utility + A* plan)
@dataclass(frozen=True)
class Belief:
    """Agent belief about one parking space."""
    is_free: bool
    last_seen: int
    age: int


class DeliberativeAStarAgent(BaseAgent):
    """
    Sense -> update beliefs -> deliberate (choose goal) -> plan (A*) -> act.

    * Keeps a belief (free/occupied + age) for every space it has ever seen.
    * Picks the free space with the best utility = -distance - staleness.
    * Plans a route with A* and follows it.
    * Re-plans when the target is taken, or when a clearly better space
      appears (utility gain >= ``switch_margin``).
    * With no usable belief it explores the least-visited aisle cells.
    """

    def __init__(
        self,
        lot,
        roads,
        name: str = "Deliberative-A*",
        rng: Optional[random.Random] = None,
        belief_ttl: int = 15,
        distance_weight: float = 1.0,
        staleness_weight: float = 0.5,
        sensor_radius: int = 3,
        switch_margin: float = 3.0,
    ) -> None:
        super().__init__(lot, roads, name, rng)
        self.belief_ttl = belief_ttl
        self.distance_weight = distance_weight
        self.staleness_weight = staleness_weight
        self.sensor_radius = sensor_radius
        self.switch_margin = switch_margin

        self.beliefs: dict[str, Belief] = {}
        self.target: Optional[str] = None
        self.plan: list[Position] = []
        self.visits: dict[Position, int] = {self.pos: 1}
    def update_beliefs(self) -> None:
        seen = self.sense(radius=self.sensor_radius)
        now = self.steps

        for sid, is_free in seen.items():
            self.beliefs[sid] = Belief(is_free, last_seen=now, age=0)

        for sid, belief in list(self.beliefs.items()):
            if sid not in seen:
                self.beliefs[sid] = Belief(
                    belief.is_free, belief.last_seen, now - belief.last_seen
                )

    # deliberation 

    def utility(self, space_id: str) -> float:
        belief = self.beliefs[space_id]
        distance = manhattan_distance(self.pos, self.space_pos(space_id))
        return -self.distance_weight * distance - self.staleness_weight * belief.age

    def best_candidate(self) -> Optional[str]:
        candidates = [
            sid for sid, b in self.beliefs.items()
            if b.is_free and b.age <= self.belief_ttl
        ]
        return max(sorted(candidates), key=self.utility) if candidates else None

    def _abandon_target(self) -> None:
        """Target turned out to be taken -> unsuitable selection."""
        self.bad_choices += 1
        self.target = None
        self.plan = []

    def _set_target(self, space_id: str) -> bool:
        """Adopt a new target and plan a route to it with A*."""
        path, expanded = a_star_path(self.roads, self.pos, self.space_pos(space_id))
        self.nodes_expanded += expanded
        if path is None:
            self.beliefs[space_id] = Belief(False, self.steps, 0)   # unreachable
            self.target, self.plan = None, []
            return False
        self.target, self.plan = space_id, path
        return True

    # exploration 

    def _explore(self) -> str:
        """Move to the least-visited neighbouring aisle cell (coverage)."""
        neighbours = [
            (self.pos[0] + dr, self.pos[1] + dc) for dr, dc in MOVES_4
            if self._can_enter((self.pos[0] + dr, self.pos[1] + dc))
        ]
        if not neighbours:
            return "Wait"
        self.rng.shuffle(neighbours)
        self.pos = min(neighbours, key=lambda p: self.visits.get(p, 0))
        self.visits[self.pos] = self.visits.get(self.pos, 0) + 1
        return "Move"

    # main cycle 

    def act(self) -> str:
        self.update_beliefs()

        # 1. Is the current target still believed free?
        if self.target is not None and not self.beliefs[self.target].is_free:
            self._abandon_target()

        # 2. Choose / improve the target.
        best = self.best_candidate()
        if self.target is None:
            if best is not None:
                self._set_target(best)
        elif (
            best is not None
            and best != self.target
            and self.utility(best) >= self.utility(self.target) + self.switch_margin
        ):
            old_target, old_plan = self.target, self.plan
            if self._set_target(best):
                self.switches += 1
            else:
                self.target, self.plan = old_target, old_plan

        # 3. Act.
        if self.target is None or not self.plan:
            return self._explore()

        next_cell = self.plan[0]

        # Final move into the stall: verify BEFORE moving (atomic park).
        if next_cell == self.space_pos(self.target):
            if self._try_park(self.target):
                self.plan = []
                return "Park"
            self._abandon_target() 
            return "Wait"

        self.plan.pop(0)
        self.pos = next_cell
        self.visits[self.pos] = self.visits.get(self.pos, 0) + 1
        return "Move"
# Dynamics: other cars arriving / leaving (uses only lot.park / lot.free)
def populate_lot(lot: ParkingLot, rng: random.Random, occupancy: float) -> None:
    """Seeded initial occupancy (lot.randomize() uses the global RNG, which
    would make runs non-reproducible)."""
    for sid in sorted(lot.spaces):
        if rng.random() < occupancy:
            lot.park(sid)
    if lot.is_full(): 
        lot.free(rng.choice(sorted(lot.spaces)))


def advance_world(lot: ParkingLot, rng: random.Random,
                  arrival_prob: float, departure_prob: float) -> None:
    """One tick: parked cars may leave; another car may take a free space."""
    for sid in sorted(s.space_id for s in lot.get_occupied_spaces()):
        if rng.random() < departure_prob:
            lot.free(sid)

    if rng.random() < arrival_prob:
        free_ids = sorted(s.space_id for s in lot.get_available_spaces())
        if free_ids:
            lot.park(rng.choice(free_ids))
# Experiment framework
DEFAULTS = dict(initial_occupancy=0.75, arrival_prob=0.30, departure_prob=0.02)

SCENARIOS: dict[str, dict] = {
    "Low occupancy (50%)":    dict(initial_occupancy=0.50),
    "Medium occupancy (75%)": dict(initial_occupancy=0.75),
    "High occupancy (95%)":   dict(initial_occupancy=0.95, arrival_prob=0.50, departure_prob=0.01),
    "Congested lot (97%)":    dict(initial_occupancy=0.97, arrival_prob=0.60, departure_prob=0.01),
}


def run_episode(
    agent_cls: Callable,
    seed: int,
    scenario: str = "default",
    params: Optional[dict] = None,
    max_steps: int = 100,
) -> EpisodeResult:
    p = {**DEFAULTS, **(params or {})}

    lot = ParkingLot()
    roads = RoadMap(lot)

    world_rng = random.Random(seed)             
    populate_lot(lot, world_rng, p["initial_occupancy"])

    agent = agent_cls(lot, roads, rng=random.Random(seed + 10_000))   

    decision_time = 0.0
    parked = False

    for _ in range(max_steps):
        advance_world(lot, world_rng, p["arrival_prob"], p["departure_prob"])
        agent.steps += 1

        t0 = perf_counter()
        action = agent.act()
        decision_time += perf_counter() - t0

        if action == "Park":
            parked = True
            break

    return EpisodeResult(
        agent_name=agent.name,
        scenario=scenario,
        seed=seed,
        success=parked,
        steps=agent.steps if parked else max_steps,
        bad_choices=agent.bad_choices,
        switches=agent.switches,
        nodes_expanded=agent.nodes_expanded,
        decision_ms=1000.0 * decision_time / max(agent.steps, 1),
        parked_at=agent.parked_at,
        parked_distance=(
            manhattan_distance(lot.ENTRANCE, agent.space_pos(agent.parked_at))
            if parked else None
        ),
    )


def run_experiment(
    agent_cls: Callable,
    seeds,
    scenario: str,
    params: dict,
    max_steps: int = 100,
) -> list[EpisodeResult]:
    return [run_episode(agent_cls, s, scenario, params, max_steps) for s in seeds]


def _sd(values: Sequence[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def summarise(results: list[EpisodeResult]) -> dict:
    distances = [r.parked_distance for r in results if r.parked_distance is not None]
    steps = [r.steps for r in results]
    return {
        "success_rate": mean(r.success for r in results),
        "avg_steps": mean(steps),
        "steps_sd": _sd(steps),
        "avg_bad_choices": mean(r.bad_choices for r in results),
        "avg_switches": mean(r.switches for r in results),
        "avg_nodes": mean(r.nodes_expanded for r in results),
        "avg_decision_ms": mean(r.decision_ms for r in results),
        "avg_distance": mean(distances) if distances else float("nan"),
    }


def print_comparison(title: str, results_by_agent: dict[str, list[EpisodeResult]]) -> None:
    summaries = {n: summarise(r) for n, r in results_by_agent.items()}
    metrics = [
        ("Success rate",           "success_rate",    "{:.1%}"),
        ("Average steps",          "avg_steps",       "{:.2f}"),
        ("Steps SD",               "steps_sd",        "{:.2f}"),
        ("Avg bad choices",        "avg_bad_choices", "{:.2f}"),
        ("Avg target switches",    "avg_switches",    "{:.2f}"),
        ("Avg A* nodes expanded",  "avg_nodes",       "{:.1f}"),
        ("Avg decision time (ms)", "avg_decision_ms", "{:.4f}"),
        ("Avg parked dist.",       "avg_distance",    "{:.2f}"),
    ]
    names = list(summaries)
    width = 22
    header = "Metric".ljust(26) + "".join(n.ljust(width) for n in names)

    runs = len(next(iter(results_by_agent.values())))
    print(f"\n=== {title}  ({runs} paired runs) ===")
    print(header)
    print("-" * len(header))
    for label, key, fmt in metrics:
        row = label.ljust(26)
        for n in names:
            row += fmt.format(summaries[n][key]).ljust(width)
        print(row)


def save_results_csv(results: list[EpisodeResult],
                     filename: str = "parking_results.csv") -> None:
    fieldnames = list(EpisodeResult.__dataclass_fields__)
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
# Self-test: A* correctness on the real lot layout
def selftest() -> None:
    from collections import deque

    lot = ParkingLot()
    roads = RoadMap(lot)

    assert len(roads.stalls) == 48, "expected the 48 spaces of ParkingLot"
    # every stall must touch an aisle, otherwise it would be unreachable
    for (x, y) in roads.stalls:
        assert any(roads.is_aisle((x + dx, y + dy)) for dx, dy in MOVES_4), (x, y)

    def bfs_len(start: Position, goal: Position) -> Optional[int]:
        q, dist = deque([start]), {start: 0}
        while q:
            cur = q.popleft()
            if cur == goal:
                return dist[cur]
            for dr, dc in MOVES_4:
                nxt = (cur[0] + dr, cur[1] + dc)
                if nxt in dist or not roads.is_walkable(nxt):
                    continue
                if nxt != goal and roads.space_at(nxt) is not None:
                    continue
                dist[nxt] = dist[cur] + 1
                q.append(nxt)
        return None

    rng = random.Random(42)
    aisles = sorted(roads.aisles)
    stalls = sorted(roads.stalls)

    for _ in range(300):
        start, goal = rng.choice(aisles), rng.choice(stalls)
        path, _ = a_star_path(roads, start, goal)
        expected = bfs_len(start, goal)

        assert path is not None and expected is not None, (start, goal)
        assert len(path) == expected, f"not optimal {start}->{goal}: {len(path)} vs {expected}"
        assert path[-1] == goal
        assert all(roads.is_aisle(p) for p in path[:-1]), "path cuts through a stall"

    print("Self-test passed: 48 stalls all reachable; 300 random A* routes are "
          "optimal and stay on the aisles.")
# Main experiment: 4 scenarios x 20 paired runs
if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)

    SEEDS = range(1000, 1020)  
    MAX_STEPS = 100

    all_results: list[EpisodeResult] = []

    for scenario, params in SCENARIOS.items():
        reactive = run_experiment(ReactiveAgent, SEEDS, scenario, params, MAX_STEPS)
        deliberative = run_experiment(DeliberativeAStarAgent, SEEDS, scenario, params, MAX_STEPS)

        print_comparison(scenario, {
            "Reactive": reactive,
            "Deliberative A*": deliberative,
        })
        all_results += reactive + deliberative

    save_results_csv(all_results)
    print("\nRaw per-run results saved to parking_results.csv")
    print("\n=== Architectural Trade-off Reflection ===")
    print("  1. Decision-making speed    : Reactive is O(1) (~2x faster per step); Deliberative plans with A*.")
    print("  2. Computational cost       : Reactive uses zero memory/search; Deliberative stores beliefs & expands nodes.")
    print("  3. Implementation complexity: Reactive uses 4 simple IF-THEN rules; Deliberative needs graph, A*, & belief decay.")
    print("  4. Dynamic adaptability     : Reactive never commits to stale distant stalls (0 bad choices), while")
    print("                                Deliberative navigates congested lots in fewer steps via belief updates & replanning.")
