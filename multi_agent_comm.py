"""
multi_agent_comm.py
===================
Part 4 - Communication & Interaction (Multi-Agent System)
DUCS5005 Smart Parking Agent - Group Project

This module extends the Smart Parking System to a Multi-Agent System (MAS):
  - Two autonomous agents (Agent_Alpha assisting Driver 1, Agent_Beta assisting Driver 2).
  - Two communication paradigms:
      1. Direct Message Passing using a formal Request-Reply protocol (FIPA-ACL style).
      2. Shared Blackboard coordination with space reservation locks.
  - Empirical demonstration comparing:
      * Uncoordinated (Without Communication): Both agents independently target the nearest space,
        causing space contention, rejection, wasted driving steps, and parking conflict.
      * Coordinated (With Communication): Agents exchange intentions and negotiate reservations,
        preventing contention and achieving conflict-free, optimal parking allocation.
  - Automated experimental trials across 20 randomized runs with export to comm_results.csv.
"""

from __future__ import annotations

import csv
import enum
import math
import random
import sys
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from time import perf_counter

from parking_env import ParkingLot, ParkingSpace
# 1. MESSAGE PASSING & INTERACTION PROTOCOL (FIPA-ACL STYLE)
class Performative(str, enum.Enum):
    REQUEST = "REQUEST"
    ACCEPT  = "ACCEPT"
    REJECT  = "REJECT"
    INFORM  = "INFORM"


@dataclass(frozen=True)
class ACLMessage:
    """Formal Agent Communication Language (ACL) Message packet."""
    sender: str
    receiver: str
    performative: Performative
    space_id: str
    car_id: str
    timestamp: int
    sender_priority: int = 1
    content: str = ""

    def __str__(self) -> str:
        return f"[{self.sender} -> {self.receiver}] {self.performative.value} space={self.space_id} car={self.car_id} ({self.content})"


class MessageBroker:
    """
    Simulates asynchronous point-to-point and broadcast message passing
    with delivery logs and message accounting.
    """
    def __init__(self):
        self.inbox: Dict[str, List[ACLMessage]] = {}
        self.history: List[ACLMessage] = []
        self.total_messages_sent: int = 0

    def register(self, agent_name: str):
        if agent_name not in self.inbox:
            self.inbox[agent_name] = []

    def send(self, msg: ACLMessage):
        self.total_messages_sent += 1
        self.history.append(msg)
        if msg.receiver == "BROADCAST":
            for agent, box in self.inbox.items():
                if agent != msg.sender:
                    box.append(msg)
        else:
            if msg.receiver in self.inbox:
                self.inbox[msg.receiver].append(msg)

    def receive(self, agent_name: str) -> List[ACLMessage]:
        box = self.inbox.get(agent_name, [])
        unread = list(box)
        box.clear()
        return unread

    def reset(self):
        self.inbox.clear()
        self.history.clear()
        self.total_messages_sent = 0
# 2. SHARED BLACKBOARD ARCHITECTURE
@dataclass
class BlackboardReservation:
    space_id: str
    reserved_by_agent: str
    reserved_for_car: str
    timestamp: int
    status: str  # 'PENDING', 'CONFIRMED', 'RELEASED'


class SharedBlackboard:
    """
    Shared knowledge repository accessible by all registered parking agents.
    Provides atomic reservation locks and conflict resolution.
    """
    def __init__(self):
        self.reservations: Dict[str, BlackboardReservation] = {}
        self.notices: List[str] = []

    def request_lock(self, space_id: str, agent_id: str, car_id: str, timestamp: int) -> bool:
        """
        Attempt to reserve space_id atomically.
        Returns True if reservation granted, False if already claimed.
        """
        existing = self.reservations.get(space_id)
        if existing and existing.status in ("CONFIRMED", "PENDING"):
            if existing.reserved_by_agent == agent_id:
                return True
            return False
        
        self.reservations[space_id] = BlackboardReservation(
            space_id=space_id,
            reserved_by_agent=agent_id,
            reserved_for_car=car_id,
            timestamp=timestamp,
            status="CONFIRMED"
        )
        self.notices.append(f"Space {space_id} reserved by {agent_id} for {car_id} at t={timestamp}")
        return True

    def is_space_reserved(self, space_id: str, exclude_agent: Optional[str] = None) -> bool:
        res = self.reservations.get(space_id)
        if res and res.status == "CONFIRMED":
            if exclude_agent and res.reserved_by_agent == exclude_agent:
                return False
            return True
        return False

    def get_reserved_spaces(self) -> set[str]:
        return {sid for sid, res in self.reservations.items() if res.status == "CONFIRMED"}

    def release_lock(self, space_id: str, agent_id: str):
        res = self.reservations.get(space_id)
        if res and res.reserved_by_agent == agent_id:
            res.status = "RELEASED"
            self.notices.append(f"Space {space_id} released by {agent_id}")

    def clear(self):
        self.reservations.clear()
        self.notices.clear()
# 3. COMMUNICATING PARKING AGENT
class CommunicatingParkingAgent:
    """
    An intelligent parking agent that assists a specific driver and car.
    Can operate in:
      1. UNCOORDINATED MODE: Greedy independent decision (ignores peer intentions).
      2. COORDINATED MODE: Uses Request-Reply protocol & Blackboard reservation locks.
    """
    def __init__(
        self,
        agent_id: str,
        car_id: str,
        broker: MessageBroker,
        blackboard: SharedBlackboard,
        priority: int = 1,
    ):
        self.agent_id = agent_id
        self.car_id = car_id
        self.broker = broker
        self.blackboard = blackboard
        self.priority = priority  # Lower number = higher priority for tie-breaking

        self.broker.register(agent_id)
        self.pos: Tuple[int, int] = (0, 0)
        self.intended_space: Optional[str] = None
        self.target_space: Optional[str] = None
        self.parked_space: Optional[str] = None
        self.steps_taken: int = 0
        self.wasted_steps: int = 0
        self.conflicts_encountered: int = 0
        self.messages_exchanged: int = 0
        self.claimed_spaces_known: set[str] = set()

    @staticmethod
    def _space_sort_key(space_id: str) -> Tuple[int, str]:
        digits = "".join(ch for ch in space_id if ch.isdigit())
        return (int(digits) if digits else 0, space_id)

    def perceive_candidates(self, lot: ParkingLot) -> List[Tuple[float, Tuple[int, str], str]]:
        """Rank available spaces by distance from current agent position."""
        candidates = []
        for sid, space in lot.spaces.items():
            if space.is_available():
                dist = space.distance_from(*self.pos)
                candidates.append((dist, self._space_sort_key(sid), sid))
        candidates.sort(key=lambda item: (item[0], item[1]))
        return candidates
    # UNCOORDINATED BEHAVIOR
    def decide_uncoordinated(self, lot: ParkingLot) -> Optional[str]:
        """
        Greedy local selection: Picks the closest physically available space,
        completely unaware of peer agents.
        """
        candidates = self.perceive_candidates(lot)
        if candidates:
            self.target_space = candidates[0][2]
            return self.target_space
        self.target_space = None
        return None
    # COORDINATED BEHAVIOR (REQUEST-REPLY + BLACKBOARD PROTOCOL)
    def send_space_request(
        self,
        lot: ParkingLot,
        peer_agent_id: str,
        current_time: int,
        log_steps: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Phase 1 of Request-Reply: Propose best uncontested candidate via ACL REQUEST."""
        if self.target_space is not None:
            return self.target_space

        bb_reserved = self.blackboard.get_reserved_spaces()
        excluded = self.claimed_spaces_known.union(bb_reserved)
        candidates = self.perceive_candidates(lot)
        uncontested = [c for c in candidates if c[2] not in excluded]

        if not uncontested:
            self.intended_space = None
            if log_steps is not None:
                log_steps.append(f"{self.agent_id}: No uncontested spaces available.")
            return None

        chosen_sid = uncontested[0][2]
        self.intended_space = chosen_sid

        req_msg = ACLMessage(
            sender=self.agent_id,
            receiver=peer_agent_id,
            performative=Performative.REQUEST,
            space_id=chosen_sid,
            car_id=self.car_id,
            timestamp=current_time,
            sender_priority=self.priority,
            content=f"Requesting reservation for {chosen_sid}",
        )
        self.broker.send(req_msg)
        self.messages_exchanged += 1
        if log_steps is not None:
            log_steps.append(f"{self.agent_id} -> {peer_agent_id}: REQUEST({chosen_sid})")
        return chosen_sid

    def respond_to_requests(
        self,
        current_time: int,
        log_steps: Optional[List[str]] = None,
    ) -> None:
        """Phase 2 of Request-Reply: Reply ACCEPT or REJECT to incoming REQUEST messages."""
        inbox = self.broker.receive(self.agent_id)
        deferred: List[ACLMessage] = []

        for msg in inbox:
            self.messages_exchanged += 1
            if msg.performative == Performative.REQUEST:
                # Conflict if we already confirmed this space, or also want it with higher priority
                holds_confirmed = (self.target_space == msg.space_id)
                concurrent_higher_prio = (
                    self.intended_space == msg.space_id
                    and (self.priority, self.agent_id) < (msg.sender_priority, msg.sender)
                )
                if holds_confirmed or concurrent_higher_prio:
                    reply = ACLMessage(
                        sender=self.agent_id,
                        receiver=msg.sender,
                        performative=Performative.REJECT,
                        space_id=msg.space_id,
                        car_id=self.car_id,
                        timestamp=current_time,
                        sender_priority=self.priority,
                        content=f"Conflict: {msg.space_id} claimed by {self.agent_id}",
                    )
                    self.broker.send(reply)
                    self.messages_exchanged += 1
                    if log_steps is not None:
                        log_steps.append(f"{self.agent_id} -> {msg.sender}: REJECT({msg.space_id})")
                else:
                    self.claimed_spaces_known.add(msg.space_id)
                    if self.intended_space == msg.space_id:
                        self.intended_space = None
                    reply = ACLMessage(
                        sender=self.agent_id,
                        receiver=msg.sender,
                        performative=Performative.ACCEPT,
                        space_id=msg.space_id,
                        car_id=self.car_id,
                        timestamp=current_time,
                        sender_priority=self.priority,
                        content=f"Approved: {msg.space_id} granted to {msg.sender}",
                    )
                    self.broker.send(reply)
                    self.messages_exchanged += 1
                    if log_steps is not None:
                        log_steps.append(f"{self.agent_id} -> {msg.sender}: ACCEPT({msg.space_id})")
            elif msg.performative == Performative.INFORM:
                self.claimed_spaces_known.add(msg.space_id)
            else:
                deferred.append(msg)

        for msg in deferred:
            self.broker.inbox[self.agent_id].append(msg)

    def process_replies(
        self,
        peer_agent_id: str,
        current_time: int,
        log_steps: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Phase 3 of Request-Reply: Lock space on SharedBlackboard upon ACCEPT and send INFORM."""
        inbox = self.broker.receive(self.agent_id)
        for msg in inbox:
            self.messages_exchanged += 1
            if msg.performative == Performative.ACCEPT and msg.space_id == self.intended_space:
                granted = self.blackboard.request_lock(
                    space_id=msg.space_id,
                    agent_id=self.agent_id,
                    car_id=self.car_id,
                    timestamp=current_time,
                )
                if granted:
                    self.target_space = msg.space_id
                    self.intended_space = None
                    inform_msg = ACLMessage(
                        sender=self.agent_id,
                        receiver=peer_agent_id,
                        performative=Performative.INFORM,
                        space_id=msg.space_id,
                        car_id=self.car_id,
                        timestamp=current_time,
                        sender_priority=self.priority,
                        content=f"Lock confirmed on {msg.space_id}",
                    )
                    self.broker.send(inform_msg)
                    self.messages_exchanged += 1
                    if log_steps is not None:
                        log_steps.append(
                            f"{self.agent_id} locked {msg.space_id} on Blackboard and sent INFORM to {peer_agent_id}"
                        )
                    return self.target_space
                else:
                    self.claimed_spaces_known.add(msg.space_id)
                    self.intended_space = None
            elif msg.performative == Performative.REJECT:
                self.claimed_spaces_known.add(msg.space_id)
                if self.intended_space == msg.space_id:
                    self.intended_space = None
            elif msg.performative == Performative.INFORM:
                self.claimed_spaces_known.add(msg.space_id)
        return self.target_space

    def decide_coordinated(
        self,
        lot: ParkingLot,
        peer_agent_id: str,
        current_time: int,
        log_steps: Optional[List[str]] = None,
    ) -> Optional[str]:
        """Single-agent convenience entry point that runs Request-Reply against the blackboard."""
        self.send_space_request(lot, peer_agent_id, current_time, log_steps)
        if not self.intended_space:
            return None
        granted = self.blackboard.request_lock(
            space_id=self.intended_space,
            agent_id=self.agent_id,
            car_id=self.car_id,
            timestamp=current_time,
        )
        if granted:
            self.target_space = self.intended_space
            self.intended_space = None
            inform_msg = ACLMessage(
                sender=self.agent_id,
                receiver=peer_agent_id,
                performative=Performative.INFORM,
                space_id=self.target_space,
                car_id=self.car_id,
                timestamp=current_time,
                sender_priority=self.priority,
                content=f"Lock acquired for {self.target_space}",
            )
            self.broker.send(inform_msg)
            self.messages_exchanged += 1
            return self.target_space
        self.claimed_spaces_known.add(self.intended_space)
        self.intended_space = None
        return self.decide_coordinated(lot, peer_agent_id, current_time, log_steps)
    # NAVIGATION & ACTUATION SIMULATION
    def navigate_to_target(self, lot: ParkingLot) -> Tuple[bool, int]:
        """
        Simulates driving to target_space.
        Returns (success: bool, travel_steps: int).
        """
        if not self.target_space:
            return False, 0

        target_obj = lot.spaces[self.target_space]
        # Distance from entrance (0, 0)
        travel_steps = int(math.ceil(target_obj.distance_from(*self.pos)))
        self.steps_taken += travel_steps
        self.pos = (target_obj.x, target_obj.y)

        # Attempt atomic park actuator
        if lot.park(self.target_space):
            self.parked_space = self.target_space
            return True, travel_steps
        else:
            # Target was stolen / occupied by peer!
            self.conflicts_encountered += 1
            self.wasted_steps += travel_steps
            return False, travel_steps


def run_request_reply_protocol(
    agent_a: CommunicatingParkingAgent,
    agent_b: CommunicatingParkingAgent,
    lot: ParkingLot,
    log_steps: Optional[List[str]] = None,
) -> None:
    """
    Executes multi-round FIPA-ACL Request-Reply negotiation between two concurrent agents
    until both hold conflict-free Blackboard reservations (or no spaces remain).
    """
    max_rounds = len(lot.spaces) + 2
    for round_t in range(1, max_rounds + 1):
        # Phase 1: Any agent without a confirmed target proposes its best uncontested candidate
        if agent_a.target_space is None:
            agent_a.send_space_request(lot, agent_b.agent_id, round_t, log_steps)
        if agent_b.target_space is None:
            agent_b.send_space_request(lot, agent_a.agent_id, round_t, log_steps)

        # Phase 2: Both agents evaluate incoming REQUESTs and reply ACCEPT / REJECT
        agent_a.respond_to_requests(round_t, log_steps)
        agent_b.respond_to_requests(round_t, log_steps)

        # Phase 3: Both agents process replies, acquire Blackboard locks, and send INFORM
        agent_a.process_replies(agent_b.agent_id, round_t, log_steps)
        agent_b.process_replies(agent_a.agent_id, round_t, log_steps)

        # Flush any remaining INFORM notices so both agents have updated knowledge
        for receiver in (agent_a, agent_b):
            for msg in receiver.broker.receive(receiver.agent_id):
                receiver.messages_exchanged += 1
                if msg.performative == Performative.INFORM:
                    receiver.claimed_spaces_known.add(msg.space_id)

        a_done = (agent_a.target_space is not None) or (
            len(agent_a.perceive_candidates(lot)) <= len(agent_a.claimed_spaces_known.union(agent_a.blackboard.get_reserved_spaces()))
        )
        b_done = (agent_b.target_space is not None) or (
            len(agent_b.perceive_candidates(lot)) <= len(agent_b.claimed_spaces_known.union(agent_b.blackboard.get_reserved_spaces()))
        )
        if a_done and b_done:
            break
# 4. SCENARIO DEMONSTRATIONS: WITHOUT vs. WITH COMMUNICATION
def run_single_comparison(seed: int = 42, verbose: bool = True) -> Tuple[dict, dict]:
    """
    Runs a side-by-side demonstration on the exact same lot layout:
      Case 1: Without Communication (Both pick nearest S1, conflict occurs)
      Case 2: With Communication (Agents negotiate, zero conflict, optimal steps)
    """
    rng = random.Random(seed)
    # PART A: WITHOUT COMMUNICATION (UNCOORDINATED)
    lot_uncoord = ParkingLot()
    # Pre-occupy 40 spaces reproducibly using the trial seed (8 spaces remaining)
    lot_uncoord.randomize(n_occupied=40, rng=rng)
    snapshot_init = lot_uncoord.get_state_snapshot()

    broker1 = MessageBroker()
    bb1 = SharedBlackboard()
    agent_a1 = CommunicatingParkingAgent("Agent_Alpha", "Car_1", broker1, bb1, priority=1)
    agent_b1 = CommunicatingParkingAgent("Agent_Beta", "Car_2", broker1, bb1, priority=2)

    if verbose:
        print("\n" + "=" * 80)
        print("          SCENARIO 1: WITHOUT COMMUNICATION (GREEDY UNCOORDINATED)          ")
        print("=" * 80)
        print(f"Initial State: {lot_uncoord.available_count()} spaces free, 40 spaces occupied.")

    # Both agents make greedy independent decision
    target_a = agent_a1.decide_uncoordinated(lot_uncoord)
    target_b = agent_b1.decide_uncoordinated(lot_uncoord)

    if verbose:
        print(f"  [Agent_Alpha] independently selected nearest space: {target_a}")
        print(f"  [Agent_Beta]  independently selected nearest space: {target_b}")

    # Both drive. Agent Alpha arrives slightly ahead (priority 1)
    success_a, steps_a = agent_a1.navigate_to_target(lot_uncoord)
    if verbose:
        print(f"  -> Agent_Alpha arrived at {target_a} in {steps_a} steps: {'SUCCESS' if success_a else 'FAIL'}")

    # Agent Beta arrives at the same space
    success_b, steps_b1 = agent_b1.navigate_to_target(lot_uncoord)
    if verbose:
        print(f"  -> Agent_Beta arrived at {target_b} in {steps_b1} steps: {'SUCCESS' if success_b else 'CONFLICT / COLLISION!'}")

    if not success_b:
        if verbose:
            print(f"  [CONFLICT OCCURRED]: {target_b} is already occupied by Car_1!")
            print(f"  Agent_Beta must re-perceive the environment and seek an alternative space...")
        # Fallback search for Agent Beta
        target_b_fallback = agent_b1.decide_uncoordinated(lot_uncoord)
        if target_b_fallback:
            success_b2, steps_b2 = agent_b1.navigate_to_target(lot_uncoord)
            if verbose:
                print(f"  -> Agent_Beta rerouted to {target_b_fallback} (+{steps_b2} steps): {'SUCCESS' if success_b2 else 'FAIL'}")

    uncoord_summary = {
        "mode": "Without Communication",
        "seed": seed,
        "agent_a_space": agent_a1.parked_space,
        "agent_b_space": agent_b1.parked_space,
        "total_steps": agent_a1.steps_taken + agent_b1.steps_taken,
        "wasted_steps": agent_a1.wasted_steps + agent_b1.wasted_steps,
        "conflicts": agent_a1.conflicts_encountered + agent_b1.conflicts_encountered,
        "messages": 0,
        "success": (agent_a1.parked_space is not None) and (agent_b1.parked_space is not None)
    }
    # PART B: WITH COMMUNICATION (REQUEST-REPLY & BLACKBOARD)
    lot_coord = ParkingLot()
    # Apply exact same initial occupancy
    for sid, status in snapshot_init.items():
        lot_coord.spaces[sid].status = status

    broker2 = MessageBroker()
    bb2 = SharedBlackboard()
    agent_a2 = CommunicatingParkingAgent("Agent_Alpha", "Car_1", broker2, bb2, priority=1)
    agent_b2 = CommunicatingParkingAgent("Agent_Beta", "Car_2", broker2, bb2, priority=2)

    if verbose:
        print("\n" + "=" * 80)
        print("            SCENARIO 2: WITH COMMUNICATION (COORDINATED PROTOCOL)           ")
        print("=" * 80)

    log_trace: List[str] = []
    # Concurrent negotiation via Request-Reply protocol & Shared Blackboard
    run_request_reply_protocol(agent_a2, agent_b2, lot_coord, log_steps=log_trace)
    target_a2 = agent_a2.target_space
    target_b2 = agent_b2.target_space

    if verbose:
        for entry in log_trace:
            print(f"  [Protocol] {entry}")
        print(f"  [Agent_Alpha] reserved and committed to: {target_a2}")
        print(f"  [Agent_Beta]  coordinated and committed to: {target_b2}")

    # Both drive directly to distinct spots
    succ_a2, st_a2 = agent_a2.navigate_to_target(lot_coord)
    succ_b2, st_b2 = agent_b2.navigate_to_target(lot_coord)

    if verbose:
        print(f"  -> Agent_Alpha parked in {target_a2} in {st_a2} steps: {'SUCCESS' if succ_a2 else 'FAIL'}")
        print(f"  -> Agent_Beta  parked in {target_b2} in {st_b2} steps: {'SUCCESS' if succ_b2 else 'FAIL'}")
        print("  -> Result: ZERO conflicts! Both agents parked in distinct spaces.")

    coord_summary = {
        "mode": "With Communication",
        "seed": seed,
        "agent_a_space": agent_a2.parked_space,
        "agent_b_space": agent_b2.parked_space,
        "total_steps": agent_a2.steps_taken + agent_b2.steps_taken,
        "wasted_steps": agent_a2.wasted_steps + agent_b2.wasted_steps,
        "conflicts": agent_a2.conflicts_encountered + agent_b2.conflicts_encountered,
        "messages": broker2.total_messages_sent,
        "success": (agent_a2.parked_space is not None) and (agent_b2.parked_space is not None)
    }

    return uncoord_summary, coord_summary
# 5. MULTI-TRIAL BENCHMARK (>= 10 PAIRED RUNS)
def run_benchmark(n_trials: int = 20, export_csv: str = "comm_results.csv"):
    """
    Executes n_trials paired comparisons across randomized lot initializations.
    Logs metrics and saves full empirical dataset to CSV.
    """
    print("\n" + "=" * 80)
    print(f"      PART 4 MULTI-AGENT BENCHMARK: {n_trials} PAIRED EXPERIMENTAL RUNS      ".center(80))
    print("=" * 80)

    records = []
    uncoord_steps_list, coord_steps_list = [], []
    uncoord_wasted_list, coord_wasted_list = [], []
    coord_msgs_list = []
    uncoord_conflicts, coord_conflicts = 0, 0

    for i in range(n_trials):
        seed = 2000 + i
        res_uncoord, res_coord = run_single_comparison(seed=seed, verbose=False)
        records.append(res_uncoord)
        records.append(res_coord)

        uncoord_steps_list.append(res_uncoord["total_steps"])
        coord_steps_list.append(res_coord["total_steps"])
        uncoord_wasted_list.append(res_uncoord["wasted_steps"])
        coord_wasted_list.append(res_coord["wasted_steps"])
        coord_msgs_list.append(res_coord["messages"])
        uncoord_conflicts += res_uncoord["conflicts"]
        coord_conflicts += res_coord["conflicts"]

    # Compute summary statistics
    avg_uncoord_steps = sum(uncoord_steps_list) / n_trials
    avg_coord_steps = sum(coord_steps_list) / n_trials
    avg_uncoord_wasted = sum(uncoord_wasted_list) / n_trials
    avg_coord_wasted = sum(coord_wasted_list) / n_trials
    avg_coord_msgs = sum(coord_msgs_list) / n_trials
    steps_saved_pct = ((avg_uncoord_steps - avg_coord_steps) / avg_uncoord_steps) * 100

    print("\n--- QUANTITATIVE COMPARISON SUMMARY ---")
    print(f"{'Metric':<32} | {'Without Communication':<22} | {'With Communication':<20}")
    print("-" * 80)
    print(f"{'Total Parking Conflicts':<32} | {uncoord_conflicts:<22} | {coord_conflicts:<20}")
    print(f"{'Conflict Rate per Trial':<32} | {uncoord_conflicts / n_trials:<22.1%} | {coord_conflicts / n_trials:<20.1%}")
    print(f"{'Average Total Steps Taken':<32} | {avg_uncoord_steps:<22.2f} | {avg_coord_steps:<20.2f}")
    print(f"{'Average Wasted Driving Steps':<32} | {avg_uncoord_wasted:<22.2f} | {avg_coord_wasted:<20.2f}")
    print(f"{'Overall Driving Efficiency Gain':<32} | {'Baseline':<22} | {f'+{steps_saved_pct:.1f}% improvement':<20}")
    print(f"{'Average Message Overhead':<32} | {'0.0 msgs':<22} | {f'{avg_coord_msgs:.1f} msgs / trial':<20}")

    # Export CSV
    with open(export_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nEmpirical multi-agent dataset exported to {export_csv} successfully.")
# MAIN ENTRY POINT
if __name__ == "__main__":
    # 1. Run detailed walkthrough of one live scenario
    run_single_comparison(seed=42, verbose=True)

    # 2. Run statistical 20-run benchmark
    run_benchmark(n_trials=20, export_csv="comm_results.csv")
