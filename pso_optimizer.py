"""
pso_optimizer.py
================
Part 5 - Nature-Inspired Optimization: Particle Swarm Optimization (PSO)
DUCS5005 Smart Parking Agent - Group Project

Option A: Particle Swarm Optimization (PSO)
This module solves the multi-criteria parking allocation problem using PSO:
  1. Multi-Objective Cost Function:
       f(x, y) = w1 * DistEntrance(x, y) + w2 * DistDestination(x, y)
                 + w3 * LocalCongestion(x, y) + PenaltyOccupied
  2. Swarm Implementation:
       - Particle position (x, y) in lot bounding box.
       - Particle velocity (vx, vy) with velocity clamping.
       - Personal best (p_best) and personal best fitness.
       - Global best (g_best) and global best fitness.
       - Dynamic inertia weight decay (w_start -> w_end).
  3. Experimental Evaluation:
       - Runs PSO over 50 iterations tracking fitness improvement.
       - Benchmarks PSO against Random Search and Naive Greedy Search across 20 trials.
       - Exports convergence history to pso_convergence.csv.
"""

from __future__ import annotations

import csv
import math
import random
import sys
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

from parking_env import ParkingLot, ParkingSpace

# 1. MULTI-FACTOR OBJECTIVE / FITNESS FUNCTION

@dataclass
class OptimizationObjective:
    """
    Evaluates candidate parking locations based on multiple real-world factors:
      - Proximity to entrance: sqrt((x - x_ent)^2 + (y - y_ent)^2)
      - Proximity to driver's destination: sqrt((x - x_dest)^2 + (y - y_dest)^2)
      - Local area congestion (density of occupied stalls within radius R)
      - Infeasibility penalty for occupied or out-of-bounds locations
    """
    lot: ParkingLot
    dest_x: float = 11.0         
    dest_y: float = 0.0
    w_entrance: float = 1.0      
    w_dest: float = 2.0          
    w_congestion: float = 1.5    
    penalty_occupied: float = 1000.0  

    def find_nearest_space(self, x: float, y: float) -> Tuple[str, ParkingSpace, float]:
        """Find the physically closest parking stall in the lot to continuous (x, y)."""
        best_sid = ""
        best_space = None
        min_dist = float("inf")
        for sid, space in self.lot.spaces.items():
            d = math.hypot(space.x - x, space.y - y)
            if d < min_dist:
                min_dist = d
                best_sid = sid
                best_space = space
        return best_sid, best_space, min_dist

    def compute_local_congestion(self, target_space: ParkingSpace, radius: float = 3.0) -> float:
        """Counts how many neighbouring stalls within radius are occupied."""
        occupied_near = 0
        total_near = 0
        for space in self.lot.spaces.values():
            if space.space_id != target_space.space_id:
                if target_space.distance_from(space.x, space.y) <= radius:
                    total_near += 1
                    if not space.is_available():
                        occupied_near += 1
        return (occupied_near / total_near) if total_near > 0 else 0.0

    def evaluate(self, x: float, y: float) -> Tuple[float, str, bool]:
        """
        Calculates the objective cost value. Lower cost is better (Minimization).
        Returns (cost, space_id, is_valid).
        """
        sid, space, dist_to_stall = self.find_nearest_space(x, y)

        if not space.is_available():
            return self.penalty_occupied + dist_to_stall, sid, False

        d_ent = space.distance_from(*self.lot.ENTRANCE)

        d_dest = space.distance_from(self.dest_x, self.dest_y)

        congestion = self.compute_local_congestion(space)

        total_cost = (
            self.w_entrance * d_ent +
            self.w_dest * d_dest +
            self.w_congestion * congestion * 10.0 +
            dist_to_stall * 0.5  
        )
        return total_cost, sid, True

# 2. PARTICLE & PARTICLE SWARM OPTIMIZER (PSO)

@dataclass
class Particle:
    """
    Represents an individual agent in the particle swarm.
    """
    x: float
    y: float
    vx: float
    vy: float
    pbest_x: float
    pbest_y: float
    pbest_cost: float
    pbest_space_id: str

    def __repr__(self) -> str:
        return f"Particle(pos=({self.x:.2f}, {self.y:.2f}), pbest_cost={self.pbest_cost:.2f}, space={self.pbest_space_id})"


class ParticleSwarmOptimizer:
    """
    Particle Swarm Optimization (PSO) for intelligent parking space allocation.

    Canonical velocity & position equations:
      v_i(t+1) = w * v_i(t) + c1 * r1 * (pbest_i - x_i(t)) + c2 * r2 * (gbest - x_i(t))
      x_i(t+1) = x_i(t) + v_i(t+1)
    """
    def __init__(
        self,
        objective: OptimizationObjective,
        num_particles: int = 25,
        max_iterations: int = 50,
        c1: float = 1.8,             
        c2: float = 1.8,             
        w_start: float = 0.9,        
        w_end: float = 0.4,         
        v_max: float = 2.5,          
        rng_seed: Optional[int] = None
    ):
        self.objective = objective
        self.num_particles = num_particles
        self.max_iterations = max_iterations
        self.c1 = c1
        self.c2 = c2
        self.w_start = w_start
        self.w_end = w_end
        self.v_max = v_max
        self.rng = random.Random(rng_seed)
        self.min_x = 0.0
        self.max_x = 12.0
        self.min_y = -5.0
        self.max_y = 5.0
        self.particles: List[Particle] = []
        self.gbest_x: float = 0.0
        self.gbest_y: float = 0.0
        self.gbest_cost: float = float("inf")
        self.gbest_space_id: str = ""
        self.convergence_history: List[float] = []

    def initialize_swarm(self):
        """Uniformly distributes particles across the parking lot bounds."""
        self.particles.clear()
        self.gbest_cost = float("inf")
        self.convergence_history.clear()

        for _ in range(self.num_particles):
            x = self.rng.uniform(self.min_x, self.max_x)
            y = self.rng.uniform(self.min_y, self.max_y)
            vx = self.rng.uniform(-self.v_max / 2, self.v_max / 2)
            vy = self.rng.uniform(-self.v_max / 2, self.v_max / 2)

            cost, sid, _ = self.objective.evaluate(x, y)

            p = Particle(
                x=x, y=y,
                vx=vx, vy=vy,
                pbest_x=x, pbest_y=y,
                pbest_cost=cost,
                pbest_space_id=sid
            )
            self.particles.append(p)

            # Update initial Global Best
            if cost < self.gbest_cost:
                self.gbest_cost = cost
                self.gbest_x = x
                self.gbest_y = y
                self.gbest_space_id = sid

    def optimize(self, verbose: bool = False) -> Tuple[str, float, List[float]]:
        """
        Executes the PSO iterative loop.
        Returns (best_space_id, best_cost, convergence_history).
        """
        self.initialize_swarm()
        self.convergence_history.append(self.gbest_cost)

        for it in range(1, self.max_iterations + 1):
            # Dynamic inertia weight decay
            w = self.w_start - ((self.w_start - self.w_end) * (it / self.max_iterations))

            for p in self.particles:
                r1 = self.rng.random()
                r2 = self.rng.random()

                # 1. Update Velocity
                new_vx = (
                    w * p.vx +
                    self.c1 * r1 * (p.pbest_x - p.x) +
                    self.c2 * r2 * (self.gbest_x - p.x)
                )
                new_vy = (
                    w * p.vy +
                    self.c1 * r1 * (p.pbest_y - p.y) +
                    self.c2 * r2 * (self.gbest_y - p.y)
                )

                # Velocity clamping to prevent swarm explosion
                p.vx = max(-self.v_max, min(self.v_max, new_vx))
                p.vy = max(-self.v_max, min(self.v_max, new_vy))

                # 2. Update Position
                p.x += p.vx
                p.y += p.vy

                # Position clamping within physical boundaries
                p.x = max(self.min_x, min(self.max_x, p.x))
                p.y = max(self.min_y, min(self.max_y, p.y))

                # 3. Fitness Evaluation
                cost, sid, is_valid = self.objective.evaluate(p.x, p.y)

                # 4. Update Personal Best
                if cost < p.pbest_cost:
                    p.pbest_cost = cost
                    p.pbest_x = p.x
                    p.pbest_y = p.y
                    p.pbest_space_id = sid

                    # 5. Update Global Best
                    if cost < self.gbest_cost:
                        self.gbest_cost = cost
                        self.gbest_x = p.x
                        self.gbest_y = p.y
                        self.gbest_space_id = sid

            self.convergence_history.append(self.gbest_cost)

            if verbose and (it % 10 == 0 or it == self.max_iterations):
                print(f"  Iteration {it:02d}/{self.max_iterations}: Global Best = {self.gbest_space_id} (Cost: {self.gbest_cost:.3f})")

        return self.gbest_space_id, self.gbest_cost, self.convergence_history

# 3. BASELINE COMPARISON: RANDOM SEARCH & GREEDY SEARCH

def run_random_search(objective: OptimizationObjective, num_samples: int = 50 * 25, seed: int = 42) -> Tuple[str, float]:
    """Uniform random sampling baseline across equivalent function evaluations."""
    rng = random.Random(seed)
    best_cost = float("inf")
    best_sid = ""
    for _ in range(num_samples):
        x = rng.uniform(0.0, 12.0)
        y = rng.uniform(-5.0, 5.0)
        cost, sid, _ = objective.evaluate(x, y)
        if cost < best_cost:
            best_cost = cost
            best_sid = sid
    return best_sid, best_cost


def run_greedy_search(objective: OptimizationObjective) -> Tuple[str, float]:
    """Naive nearest-to-entrance baseline: ignores destination and congestion."""
    available = objective.lot.get_available_spaces()
    if not available:
        return "", float("inf")
    nearest = min(
        available,
        key=lambda s: (
            s.distance_from(*objective.lot.ENTRANCE),
            int("".join(ch for ch in s.space_id if ch.isdigit()) or 0),
            s.space_id,
        ),
    )
    cost, _, _ = objective.evaluate(nearest.x, nearest.y)
    return nearest.space_id, cost

# 4. EXPERIMENT & CSV BENCHMARK

def run_experiment_suite():
    print("=" * 80)
    print("      PART 5: NATURE-INSPIRED OPTIMIZATION (PARTICLE SWARM OPTIMIZATION)      ".center(80))
    print("=" * 80)

    # Initialize a reproducible semi-occupied realistic parking lot
    lot = ParkingLot()
    lot.randomize(n_occupied=30, rng=random.Random(42))

    # Destination: East Wing Mall Entrance at (11, 0)
    dest_x, dest_y = 11.0, 0.0
    obj = OptimizationObjective(lot=lot, dest_x=dest_x, dest_y=dest_y)

    print(f"\nOptimization Parameters:")
    print(f"  - Lot Capacity: 48 spaces ({lot.available_count()} available, {lot.occupied_count()} occupied)")
    print(f"  - Driver Entrance: (0, 0)")
    print(f"  - Driver Destination: Elevator / Mall Door at ({dest_x}, {dest_y})")
    print(f"  - Weights: w_entrance={obj.w_entrance}, w_destination={obj.w_dest}, w_congestion={obj.w_congestion}")
    print(f"  - Swarm Size: 25 particles | Iterations: 50 | Inertia Decay: 0.9 -> 0.4")

    # Run PSO
    print("\n--- Running Particle Swarm Optimization (PSO) ---")
    pso = ParticleSwarmOptimizer(objective=obj, num_particles=25, max_iterations=50, rng_seed=42)
    best_space, best_cost, history = pso.optimize(verbose=True)

    # Baselines
    rand_space, rand_cost = run_random_search(obj, num_samples=25 * 50, seed=42)
    greedy_space, greedy_cost = run_greedy_search(obj)

    opt_space_obj = lot.spaces[best_space]

    def _status_label(cost: float, best: float) -> str:
        if abs(cost - best) <= 1e-6:
            return "OPTIMAL"
        return f"+{((cost - best) / best) * 100:.1f}% cost"

    overall_best = min(best_cost, rand_cost, greedy_cost)

    print("\n" + "=" * 80)
    print("                          OPTIMIZATION RESULTS SUMMARY                          ")
    print("=" * 80)
    print(f"{'Method / Algorithm':<26} | {'Allocated Space':<16} | {'Objective Cost':<16} | {'Status':<14}")
    print("-" * 80)
    print(f"{'Particle Swarm (PSO)':<26} | {best_space:<16} | {best_cost:<16.3f} | {_status_label(best_cost, overall_best):<14}")
    print(f"{'Random Search Baseline':<26} | {rand_space:<16} | {rand_cost:<16.3f} | {_status_label(rand_cost, overall_best):<14}")
    print(f"{'Greedy Entrance Baseline':<26} | {greedy_space:<16} | {greedy_cost:<16.3f} | {_status_label(greedy_cost, overall_best):<14}")
    print("-" * 80)
    print(f"\nOptimal Space Details:")
    print(f"  - Space ID: {best_space} at coordinates ({opt_space_obj.x}, {opt_space_obj.y})")
    print(f"  - Distance from Entrance: {opt_space_obj.distance_from(*lot.ENTRANCE):.2f}")
    print(f"  - Distance to Mall Destination: {opt_space_obj.distance_from(dest_x, dest_y):.2f}")
    print(f"  - Initial Swarm Fitness: {history[0]:.3f} -> Converged Fitness: {history[-1]:.3f}")
    improvement = ((history[0] - history[-1]) / history[0]) * 100 if history and history[0] > 0 else 0.0
    print(f"  - Percentage Fitness Improvement: {improvement:.2f}%")

    # Export convergence history
    export_csv = "pso_convergence.csv"
    with open(export_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "gbest_cost"])
        for it, val in enumerate(history):
            writer.writerow([it, val])
    print(f"\nConvergence curve history saved to {export_csv} successfully.")

    # Multi-trial evaluation (20 trials)
    print("\n--- Running 20 Randomized Trials ---")
    pso_costs, random_costs, greedy_costs = [], [], []
    for trial in range(20):
        t_lot = ParkingLot()
        t_lot.randomize(n_occupied=32, rng=random.Random(500 + trial))
        t_obj = OptimizationObjective(lot=t_lot, dest_x=dest_x, dest_y=dest_y)

        t_pso = ParticleSwarmOptimizer(objective=t_obj, num_particles=20, max_iterations=30, rng_seed=100 + trial)
        _, p_cost, _ = t_pso.optimize(verbose=False)
        pso_costs.append(p_cost)

        _, r_cost = run_random_search(t_obj, num_samples=20 * 30, seed=100 + trial)
        random_costs.append(r_cost)

        _, g_cost = run_greedy_search(t_obj)
        greedy_costs.append(g_cost)

    avg_pso = sum(pso_costs) / len(pso_costs)
    avg_rnd = sum(random_costs) / len(random_costs)
    avg_grd = sum(greedy_costs) / len(greedy_costs)
    print(
        f"20-Trial Mean Objective Cost: PSO = {avg_pso:.3f} | "
        f"Random Search = {avg_rnd:.3f} ({((avg_rnd - avg_pso)/avg_rnd)*100:.1f}% worse) | "
        f"Greedy Entrance = {avg_grd:.3f} ({((avg_grd - avg_pso)/avg_grd)*100:.1f}% worse)"
    )


if __name__ == "__main__":
    run_experiment_suite()
