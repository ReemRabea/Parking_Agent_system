"""
parking_env.py
==============
Shared parking environment simulation for the DUCS5005 Smart Parking Agent project.

This module defines the ParkingSpace and ParkingLot classes.
Every part of the project (Parts 2-5) imports this module to access
the same environment. Do NOT put agent logic, rules, or optimisation
code in this file - keep it as a neutral, reusable environment only.

Parking Lot Layout
------------------
48 spaces arranged across a Central Main Road (y = 0) with 3 upper branches
(y = 1..4) and 3 lower branches (y = -1..-4). Each branch has 4 stalls on the
left and 4 stalls on the right. The entrance is fixed at position (0, 0).

Coordinates are integer (x, y) grid positions.
Distances are computed using Euclidean distance: sqrt((x2-x1)^2 + (y2-y1)^2)

Design notes for project parts
------------------------------
  Part 2: reads space status via get_state_snapshot() to evaluate logic rules.
  Part 3: uses randomize() / seeded RNG to compare reactive vs deliberative runs.
  Part 4: coordinates two agents via FIPA-ACL Request-Reply & SharedBlackboard.
  Part 5: uses (x, y) coordinates as the PSO search space.
"""

import math
import random
from typing import Optional

# ParkingSpace - represents a single parking space
class ParkingSpace:
    """
    One parking space inside the lot.

    Attributes
    ----------
    space_id : str
        Unique identifier for this space, e.g. "S1", "S10".
    x : int
        Horizontal grid position (column index).
    y : int
        Vertical grid position (row index).
    status : str
        Current status - either ParkingSpace.AVAILABLE or ParkingSpace.OCCUPIED.

    Design note
    -----------
    Status constants (AVAILABLE, OCCUPIED) are defined as class-level strings
    so that every other file refers to the same values:
        ParkingSpace.AVAILABLE  ->  "available"
        ParkingSpace.OCCUPIED   ->  "occupied"
    """

    AVAILABLE = "available"
    OCCUPIED  = "occupied"

    def __init__(self, space_id: str, x: int, y: int):
        self.space_id = space_id
        self.x = x
        self.y = y
        self.status = self.AVAILABLE   # Every space starts as available
    # Status query
    def is_available(self) -> bool:
        """Return True if this space can be parked in right now."""
        return self.status == self.AVAILABLE
    # Distance calculation
    def distance_from(self, x: float, y: float) -> float:
        """
        Return the Euclidean distance between this space and the point (x, y).

        Formula: sqrt( (self.x - x)^2 + (self.y - y)^2 )

        Example:
            S1 is at (1, 1). Entrance is at (0, 0).
            distance = sqrt((1-0)^2 + (1-0)^2) = sqrt(2) ~ 1.41

        Used by:
          - Agents (Parts 3-4) to find the closest available space.
          - PSO (Part 5) as part of the objective function.

        Parameters
        ----------
        x, y : float
            The reference point to measure distance from.
        """
        return math.sqrt((self.x - x) ** 2 + (self.y - y) ** 2)
    # String representation (for printing and debugging)
    def __repr__(self) -> str:
        tag = "avl" if self.is_available() else "occ"
        return f"Space({self.space_id}, {tag}, ({self.x},{self.y}))"
# ParkingLot - the complete environment
class ParkingLot:
    """
    The shared parking environment used by all parts of the project.

    Contains 48 ParkingSpace objects (S1-S48) across 6 branches along a central road.
    Provides methods to read state (sensors) and change state (actuators).

    Class constant
    --------------
    ENTRANCE : tuple
        The (x, y) position of the lot entrance. Fixed at (0, 0).
        Agents use this as the starting point for distance calculations.

    Usage (quick example)
    ---------------------
        from parking_env import ParkingLot

        lot = ParkingLot()
        lot.randomize(n_occupied=4)   # occupy 4 random spaces
        lot.print_layout()            # display the grid

        available = lot.get_available_spaces()
        print(available)

        lot.park("S3")    # a car parks in S3
        lot.free("S3")    # the car leaves S3
    """
    ENTRANCE: tuple = (0, 0)

    # Layout table: (space_id, x, y)
    # Central Main Road runs along y=0.
    # 3 Branches Upwards (y=1..4) and 3 Branches Downwards (y=-1..-4).
    # Each branch has 4 stalls on the Left and 4 stalls on the Right.
    _LAYOUT = [
        # Upper Section (above main road, y > 0)
        # Branch 1 (Upper) - Left (x=1) & Right (x=3), Rows y=1..4
        ("S1",  1,  1), ("S2",  1,  2), ("S3",  1,  3), ("S4",  1,  4),
        ("S5",  3,  1), ("S6",  3,  2), ("S7",  3,  3), ("S8",  3,  4),
        # Branch 2 (Upper) - Left (x=5) & Right (x=7), Rows y=1..4
        ("S9",  5,  1), ("S10", 5,  2), ("S11", 5,  3), ("S12", 5,  4),
        ("S13", 7,  1), ("S14", 7,  2), ("S15", 7,  3), ("S16", 7,  4),
        # Branch 3 (Upper) - Left (x=9) & Right (x=11), Rows y=1..4
        ("S17", 9,  1), ("S18", 9,  2), ("S19", 9,  3), ("S20", 9,  4),
        ("S21", 11, 1), ("S22", 11, 2), ("S23", 11, 3), ("S24", 11, 4),

        # Lower Section (below main road, y < 0)
        # Branch 1 (Lower) - Left (x=1) & Right (x=3), Rows y=-1..-4
        ("S25", 1, -1), ("S26", 1, -2), ("S27", 1, -3), ("S28", 1, -4),
        ("S29", 3, -1), ("S30", 3, -2), ("S31", 3, -3), ("S32", 3, -4),
        # Branch 2 (Lower) - Left (x=5) & Right (x=7), Rows y=-1..-4
        ("S33", 5, -1), ("S34", 5, -2), ("S35", 5, -3), ("S36", 5, -4),
        ("S37", 7, -1), ("S38", 7, -2), ("S39", 7, -3), ("S40", 7, -4),
        # Branch 3 (Lower) - Left (x=9) & Right (x=11), Rows y=-1..-4
        ("S41", 9, -1), ("S42", 9, -2), ("S43", 9, -3), ("S44", 9, -4),
        ("S45", 11, -1), ("S46", 11, -2), ("S47", 11, -3), ("S48", 11, -4),
    ]

    def __init__(self):
        """Create the parking lot. All 48 spaces start as available."""
        # self.spaces is a dict: { "S1": ParkingSpace, "S2": ParkingSpace, ... }
        # A dict lets us look up any space by ID in O(1) time.
        self.spaces: dict = {}
        self._build_lot()

    def _build_lot(self):
        """
        Populate self.spaces from the _LAYOUT table.

        Called once during __init__. Kept separate so the layout is
        easy to modify without touching any other method.
        """
        for space_id, x, y in self._LAYOUT:
            self.spaces[space_id] = ParkingSpace(space_id, x, y)
    # Core actuator methods - these change the environment state
    def park(self, space_id: str) -> bool:
        """
        Mark a space as occupied - simulates a car parking there.

        This is the primary ACTUATOR in the simulation.
        An agent calls this when it decides where to send the driver.

        Returns
        -------
        True  : space existed, was available, is now occupied.
        False : space does not exist, or was already occupied.

        Example
        -------
            success = lot.park("S1")
            if success:
                print("Car parked in S1")
            else:
                print("S1 was already taken!")
        """
        space = self.spaces.get(space_id)
        if space and space.is_available():
            space.status = ParkingSpace.OCCUPIED
            return True
        return False

    def free(self, space_id: str) -> bool:
        """
        Mark a space as available - simulates a car leaving.

        Returns True if the operation succeeded.
        """
        space = self.spaces.get(space_id)
        if space:
            space.status = ParkingSpace.AVAILABLE
            return True
        return False

    def reset(self):
        """
        Set ALL spaces back to 'available'.

        Called at the start of each test run in Part 3 to ensure
        every trial starts from a clean state.
        """
        for space in self.spaces.values():
            space.status = ParkingSpace.AVAILABLE

    def randomize(self, n_occupied: int, rng: Optional[random.Random] = None):
        """
        Randomly mark n_occupied spaces as occupied; reset the rest.

        Used across experiments to generate reproducible or random parking lot
        configurations.

        Parameters
        ----------
        n_occupied : int
            How many spaces to mark as occupied.
            Capped at len(self.spaces) (48).
        rng : random.Random, optional
            Optional random generator for reproducible layouts.

        Example
        -------
            lot.randomize(15)                        # 15 random spaces occupied
            lot.randomize(15, rng=random.Random(42)) # reproducible layout
        """
        self.reset()
        n_occupied = min(n_occupied, len(self.spaces))
        sampler = rng.sample if rng is not None else random.sample
        chosen_ids = sampler(list(self.spaces.keys()), n_occupied)
        for space_id in chosen_ids:
            self.spaces[space_id].status = ParkingSpace.OCCUPIED
    # Sensor methods - these read the environment state without changing it
    def get_space(self, space_id: str):
        """
        Return the ParkingSpace object for a given ID.

        Returns None if the ID does not exist (avoids KeyError).

        Example
        -------
            s1 = lot.get_space("S1")
            print(s1.status)   # "available"
        """
        return self.spaces.get(space_id)

    def get_available_spaces(self) -> list:
        """
        Return a list of all ParkingSpace objects that are currently available.

        Agents use this method to see which spaces are free.
        """
        return [s for s in self.spaces.values() if s.is_available()]

    def get_occupied_spaces(self) -> list:
        """Return a list of all ParkingSpace objects that are occupied."""
        return [s for s in self.spaces.values() if not s.is_available()]

    def is_full(self) -> bool:
        """
        Return True if every space in the lot is occupied.

        An agent checks this to decide whether to inform the driver
        that no parking is available.
        """
        return len(self.get_available_spaces()) == 0

    def available_count(self) -> int:
        """Return how many spaces are currently available."""
        return len(self.get_available_spaces())

    def occupied_count(self) -> int:
        """Return how many spaces are currently occupied."""
        return len(self.get_occupied_spaces())

    def spaces_by_distance(self, from_x: float = 0.0, from_y: float = 0.0) -> list:
        """
        Return ALL spaces sorted by Euclidean distance from a given point.

        Defaults to measuring from the entrance (0, 0).

        Why this matters
        ----------------
        Agents (Part 3) use this to find the closest available space.
        PSO (Part 5) uses the coordinates for its objective function.

        Example
        -------
            # Spaces sorted nearest-to-entrance first:
            ranked = lot.spaces_by_distance()

            # Spaces sorted nearest-to-destination (shop at position (5, 3)):
            ranked = lot.spaces_by_distance(from_x=5, from_y=3)
        """
        return sorted(
            self.spaces.values(),
            key=lambda s: s.distance_from(from_x, from_y)
        )

    def get_state_snapshot(self) -> dict:
        """
        Return a plain dict snapshot of the lot's current state.

        Format: { "S1": "available", "S2": "occupied", ... }

        This is what an agent's sensor reads at any given moment.
        It is a copy of statuses only - agents cannot accidentally
        modify the lot by changing the snapshot.

        Used extensively in Part 2 (logic rules) and Part 3 (run logging).
        """
        return {sid: space.status for sid, space in self.spaces.items()}
    # Display helpers - for terminal output and debugging
    def print_layout(self):
        """
        Print a readable ASCII grid of the parking lot to the terminal.

        Displays 3 upper branches (above central road) and 3 lower branches
        (below central road), each with 4 stalls on the Left and 4 stalls on the Right.
        """
        width = 86
        print("\n" + "=" * width)
        print("          SMART PARKING LOT (48 SPACES - CENTRAL MAIN ROAD)".center(width))
        print("=" * width)
        print("               [BRANCH 1]                 [BRANCH 2]                 [BRANCH 3]")
        print("           Left         Right         Left         Right         Left         Right")
        print("  " + "-" * (width - 4))

        # Upper rows: y=4 down to y=1
        for y in (4, 3, 2, 1):
            line = f"  Row {y}: "
            for (lx, rx) in [(1, 3), (5, 7), (9, 11)]:
                sl = next((s for s in self.spaces.values() if s.x == lx and s.y == y), None)
                sr = next((s for s in self.spaces.values() if s.x == rx and s.y == y), None)
                tag_l = f"[{sl.space_id}:{('avl' if sl.is_available() else 'occ')}]" if sl else " " * 10
                tag_r = f"[{sr.space_id}:{('avl' if sr.is_available() else 'occ')}]" if sr else " " * 10
                line += f"{tag_l:>11}  {tag_r:<11}   "
            print(line)

        # Central Main Road
        print("  " + "=" * (width - 4))
        print("  [ENTRANCE (0,0)] ===>>> CENTRAL MAIN ROAD ===>>> " + "=" * 32)
        print("  " + "=" * (width - 4))

        # Lower rows: y=-1 down to y=-4
        for y in (-1, -2, -3, -4):
            line = f"  Row {abs(y)}: "
            for (lx, rx) in [(1, 3), (5, 7), (9, 11)]:
                sl = next((s for s in self.spaces.values() if s.x == lx and s.y == y), None)
                sr = next((s for s in self.spaces.values() if s.x == rx and s.y == y), None)
                tag_l = f"[{sl.space_id}:{('avl' if sl.is_available() else 'occ')}]" if sl else " " * 10
                tag_r = f"[{sr.space_id}:{('avl' if sr.is_available() else 'occ')}]" if sr else " " * 10
                line += f"{tag_l:>11}  {tag_r:<11}   "
            print(line)

        print(f"\n  [ENTRANCE] at {self.ENTRANCE}")
        print(f"  Available: {self.available_count()} | Occupied: {self.occupied_count()} | Total: {len(self.spaces)}")
        print("=" * width + "\n")

    def print_distances(self, from_x: float = 0.0, from_y: float = 0.0):
        """
        Print all spaces and their distances from a given point, sorted nearest first.

        Useful for understanding how agents prioritise spaces and
        for verifying PSO results in Part 5.

        Example
        -------
            lot.print_distances()              # from entrance
            lot.print_distances(5, 3)          # from a destination point
        """
        label = f"({from_x}, {from_y})"
        print(f"\n  Distances from {label}:")
        print(f"  {'Space':<8} {'Status':<12} {'x':>4} {'y':>4} {'Distance':>10}")
        print(f"  {'-'*44}")
        for space in self.spaces_by_distance(from_x, from_y):
            dist = space.distance_from(from_x, from_y)
            print(
                f"  {space.space_id:<8} "
                f"{space.status:<12} "
                f"{space.x:>4} "
                f"{space.y:>4} "
                f"{dist:>10.2f}"
            )
        print()
# Quick demonstration - run this file directly to test the environment
if __name__ == "__main__":
    print(">>> Creating parking lot...")
    lot = ParkingLot()
    print("\n[1] All spaces available at start:")
    lot.print_layout()
    print("[2] Parking cars in S2, S5, S8...")
    lot.park("S2")
    lot.park("S5")
    lot.park("S8")
    lot.print_layout()
    print("[3] State snapshot (what an agent's sensor reads):")
    snapshot = lot.get_state_snapshot()
    for space_id, status in snapshot.items():
        print(f"    {space_id}: {status}")
    print("\n[4] Available spaces:")
    for s in lot.get_available_spaces():
        print(f"    {s}")
    print("\n[5] All spaces ranked by distance from entrance (0, 0):")
    lot.print_distances()
    print("[6] Randomizing lot (15 spaces occupied)...")
    lot.randomize(n_occupied=15)
    lot.print_layout()
    print("[7] Filling ALL spaces...")
    lot.randomize(n_occupied=48)
    lot.print_layout()
    print(f"    Is lot full? {lot.is_full()}")
    print("[8] Resetting lot...")
    lot.reset()
    print(f"    Available after reset: {lot.available_count()}")
