"""
logic_agent.py
====================
Part 2 - Logic and Formal Agent Modelling
DUCS5005 Smart Parking Agent - Group Project

This module implements formal logic modelling and rule-based reasoning for the Smart Parking Agent:
  1. Formal Notation: Predicates representing States, Goals, and Constraints.
  2. Knowledge Base (KB): Stores grounded facts derived from environmental percepts.
  3. Inference Engine: Forward-chaining rule-based deduction using Modus Ponens.
  4. LogicParkingAgent: Reasons over facts to select safe, valid actions.
  5. Demonstrations & Experiments:
     - Scenario A: Partial occupancy (proving CanPark vs CannotPark).
     - Scenario B: Full lot (proving LotFull and ActionInformDriver).
     - Scenario C: Real-time dynamic change (monotonicity & temporal challenges).
  6. Critical Reflection: Analysis of limitations of formal logic in dynamic domains.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import math
from parking_env import ParkingLot, ParkingSpace
# 1. FORMAL LOGIC PREDICATES & DATA STRUCTURES
@dataclass(frozen=True)
class Fact:
    """Represents a grounded first-order logic proposition, e.g. Available(S1)."""
    predicate: str
    arguments: Tuple[str, ...]

    def __str__(self) -> str:
        args_str = ", ".join(self.arguments)
        return f"{self.predicate}({args_str})"


@dataclass
class LogicRule:
    """
    Defines a formal Horn clause rule:
        Antecedents (Conditions)  ===>  Consequent (Conclusion)
    """
    rule_id: str
    name: str
    antecedents_description: str
    consequent_description: str

    def __str__(self) -> str:
        return f"[{self.rule_id}] {self.antecedents_description}  ===>  {self.consequent_description}"


@dataclass
class LogicDecision:
    """The reasoned action and its formal proof chain."""
    action_type: str                   # 'SELECT_SPACE' or 'INFORM_FULL'
    target_space_id: Optional[str]     # e.g. 'S1'
    target_distance: Optional[float]   # distance from entrance
    car_id: str
    proof_steps: List[str]             # Step-by-step derivation history
# 2. LOGIC KNOWLEDGE BASE & INFERENCE ENGINE
class KnowledgeBase:
    """
    Stores grounded logical facts known to the agent at a given time step.
    Maintains a set of atomic sentences (e.g., Available(S1), Occupied(S2)).
    """

    def __init__(self):
        self.facts: set[Fact] = set()

    def tell(self, fact: Fact):
        """Add a verified fact to the Knowledge Base."""
        self.facts.add(fact)

    def retract(self, fact: Fact):
        """Remove a fact when the environment changes."""
        self.facts.discard(fact)

    def ask(self, predicate: str, *args) -> bool:
        """Query if a specific fact is true in the Knowledge Base."""
        target = Fact(predicate, tuple(args))
        return target in self.facts

    def query_all(self, predicate: str) -> List[Fact]:
        """Find all facts matching a given predicate."""
        return [f for f in self.facts if f.predicate == predicate]

    def clear(self):
        self.facts.clear()
# 3. RULE-BASED LOGIC PARKING AGENT
class LogicParkingAgent:
    """
    An Intelligent Agent that reasons about parking actions using formal logic rules.

    Formal Logic Model:
    -------------------
    States:
      - Available(s): Space 's' is empty.
      - Occupied(s): Space 's' has a car parked in it.

    Goals:
      - Parked(c, s): Car 'c' is safely parked in space 's'.

    Constraints & Rules:
      - R1: FOR ALL s, c: Occupied(s)  => CannotPark(c, s)
      - R2: FOR ALL s, c: Available(s) => CanPark(c, s)
      - R3: (FOR ALL s: Occupied(s))   => LotFull()
      - R4: LotFull()                  => ActionInformDriver("No spaces available")
      - R5: CanPark(c, s) AND Nearest(s) => ActionSelectSpace(c, s)
    """

    RULES = [
        LogicRule(
            rule_id="R1",
            name="Occupancy Constraint",
            antecedents_description="Occupied(s)",
            consequent_description="CannotPark(c, s)"
        ),
        LogicRule(
            rule_id="R2",
            name="Availability Permission",
            antecedents_description="Available(s)",
            consequent_description="CanPark(c, s)"
        ),
        LogicRule(
            rule_id="R3",
            name="Capacity Constraint",
            antecedents_description="ALL s: Occupied(s)",
            consequent_description="LotFull()"
        ),
        LogicRule(
            rule_id="R4",
            name="Exhaustion Action",
            antecedents_description="LotFull()",
            consequent_description="ActionInformDriver('No spaces available')"
        ),
        LogicRule(
            rule_id="R5",
            name="Optimal Selection",
            antecedents_description="CanPark(c, s) AND Nearest(s)",
            consequent_description="ActionSelectSpace(c, s)"
        ),
    ]

    def __init__(self, agent_id: str = "LogicAgent_1"):
        self.agent_id = agent_id
        self.kb = KnowledgeBase()
        self._lot: Optional[ParkingLot] = None

    @staticmethod
    def _space_sort_key(space_id: str) -> Tuple[int, str]:
        """Deterministic tie-breaker ordering S1 < S2 < ... < S25 < S48."""
        digits = "".join(ch for ch in space_id if ch.isdigit())
        return (int(digits) if digits else 0, space_id)

# SENSING (PERCEPTION)
    def perceive(self, lot: ParkingLot):
        """
        Sensory method: converts physical environment state into formal logical facts.
        Populates the Knowledge Base (KB).
        """
        self._lot = lot
        self.kb.clear()
        snapshot = lot.get_state_snapshot()

        for space_id, status in snapshot.items():
            if status == ParkingSpace.AVAILABLE:
                self.kb.tell(Fact("Available", (space_id,)))
            elif status == ParkingSpace.OCCUPIED:
                self.kb.tell(Fact("Occupied", (space_id,)))
    # REASONING & INFERENCE ENGINE
    def derive_intermediate_rules(self, car_id: str):
        """
        Derives CanPark and CannotPark facts based on currently known Available and Occupied facts.
        """
        occ_facts = self.kb.query_all("Occupied")
        avail_facts = self.kb.query_all("Available")
        for f in occ_facts:
            sid = f.arguments[0]
            self.kb.tell(Fact("CannotPark", (car_id, sid)))
        for f in avail_facts:
            sid = f.arguments[0]
            self.kb.tell(Fact("CanPark", (car_id, sid)))

    def reason(self, car_id: str, lot: Optional[ParkingLot] = None) -> LogicDecision:
        """
        Applies formal rule-based inference (Forward Chaining) over the KB:
          Step 1: Apply R1 & R2 to establish CanPark and CannotPark facts.
          Step 2: Check R3 & R4 if all spaces are occupied.
          Step 3: If spaces are available, identify Nearest(s) and apply R5.
        """
        if lot is not None:
            self.perceive(lot)
        active_lot = lot if lot is not None else self._lot
        if active_lot is None:
            raise ValueError("No ParkingLot provided or previously perceived.")

        proof_steps: List[str] = []
        proof_steps.append(f"Starting formal inference for car '{car_id}'...")

        # Count facts
        avail_facts = self.kb.query_all("Available")
        occ_facts = self.kb.query_all("Occupied")
        total_spaces = len(avail_facts) + len(occ_facts)

        proof_steps.append(f"Percepts loaded into KB: {len(avail_facts)} Available, {len(occ_facts)} Occupied (Total: {total_spaces}).")

        # Step 1: Infer CannotPark and CanPark
        self.derive_intermediate_rules(car_id)

        # Step 2: Evaluate LotFull (Rule R3 & R4)
        if len(avail_facts) == 0:
            self.kb.tell(Fact("LotFull", ()))
            proof_steps.append("Triggered [R3]: All spaces are Occupied(s) ===> LotFull() derived.")
            proof_steps.append("Triggered [R4]: LotFull() ===> ActionInformDriver('No spaces available').")
            return LogicDecision(
                action_type="INFORM_FULL",
                target_space_id=None,
                target_distance=None,
                car_id=car_id,
                proof_steps=proof_steps
            )

        # Step 3: Find Nearest available space among CanPark candidates for this car
        can_park_facts = [
            f for f in self.kb.query_all("CanPark")
            if f.arguments[0] == car_id
        ]
        proof_steps.append(f"Derived {len(can_park_facts)} candidate spaces satisfying CanPark({car_id}, s).")

        # Rank candidates by Euclidean distance from entrance (0, 0) with deterministic tie-breaking
        candidates = []
        for f in can_park_facts:
            sid = f.arguments[1]
            space = active_lot.spaces[sid]
            dist = space.distance_from(*active_lot.ENTRANCE)
            candidates.append((dist, self._space_sort_key(sid), sid, space))

        candidates.sort(key=lambda item: (item[0], item[1]))
        best_dist, _, best_sid, best_space = candidates[0]

        # Assert Nearest fact
        self.kb.tell(Fact("Nearest", (best_sid,)))
        proof_steps.append(f"Nearest space evaluated: Nearest({best_sid}) with distance = {best_dist:.2f}.")

        # Trigger Rule R5
        proof_steps.append(f"Triggered [R5]: CanPark({car_id}, {best_sid}) AND Nearest({best_sid}) ===> ActionSelectSpace({car_id}, {best_sid}).")

        return LogicDecision(
            action_type="SELECT_SPACE",
            target_space_id=best_sid,
            target_distance=best_dist,
            car_id=car_id,
            proof_steps=proof_steps
        )
    # ACTUATION
    def act(self, decision: LogicDecision, lot: ParkingLot) -> bool:
        """
        Executes the deduced logical action on the physical/simulated environment.
        """
        if decision.action_type == "SELECT_SPACE" and decision.target_space_id:
            success = lot.park(decision.target_space_id)
            if success:
                self.kb.tell(Fact("Parked", (decision.car_id, decision.target_space_id)))
            return success
        elif decision.action_type == "INFORM_FULL":
            return True
        return False
# 4. EXPERIMENTAL DEMONSTRATION
def print_section(title: str):
    print("\n" + "=" * 80)
    print(f"  {title}".center(80))
    print("=" * 80)


def run_demonstration():
    print_section("PART 2: LOGIC & FORMAL AGENT MODELLING DEMONSTRATION")
    print("This demonstration proves how formal logic rules govern agent behavior.")

    # Display defined formal rules
    print("\n--- FORMAL RULE SPECIFICATION ---")
    for rule in LogicParkingAgent.RULES:
        print(f"  {rule}")
    # EXPERIMENT 1: Partial Occupancy Deduction
    print_section("EXPERIMENT 1: Rule-Based Deduction in Partial Occupancy")
    lot = ParkingLot()
    lot.reset()

    # Occupy nearest spaces to test constraint deduction
    occupied_test_set = ["S1", "S25", "S2", "S26"]
    for sid in occupied_test_set:
        lot.park(sid)

    print(f"Pre-condition: {len(occupied_test_set)} spaces manually occupied: {occupied_test_set}")
    print(f"Lot Status: {lot.available_count()} available, {lot.occupied_count()} occupied.")

    agent = LogicParkingAgent("Agent_Alpha")
    agent.perceive(lot)

    car_id = "Car_101"
    decision = agent.reason(car_id, lot)

    print("\n[Logical Derivation Chain]:")
    for step in decision.proof_steps:
        print(f"  -> {step}")

    print(f"\n[Final Action Output]: {decision.action_type} -> Target: {decision.target_space_id} (Distance: {decision.target_distance:.2f})")

    # Actuate
    success = agent.act(decision, lot)
    goal_reached = agent.kb.ask("Parked", car_id, decision.target_space_id)
    print(f"[Actuation Result]: Parking in {decision.target_space_id} was {'SUCCESSFUL' if success else 'FAILED'}.")
    print(f"[Goal Verification]: Parked({car_id}, {decision.target_space_id}) in KB = {goal_reached}")
    print(f"Post-action check: Is {decision.target_space_id} available? {lot.spaces[decision.target_space_id].is_available()}")
    # EXPERIMENT 2: Fully Occupied Lot (Boundary Test)
    print_section("EXPERIMENT 2: Full Lot Deduction & Driver Notification")
    lot_full = ParkingLot()
    lot_full.randomize(n_occupied=len(lot_full.spaces))  # Fill all 48 spaces

    print(f"Pre-condition: Lot randomized to full capacity. Available = {lot_full.available_count()}.")

    agent.perceive(lot_full)
    decision_full = agent.reason("Car_999", lot_full)

    print("\n[Logical Derivation Chain]:")
    for step in decision_full.proof_steps:
        print(f"  -> {step}")

    print(f"\n[Final Action Output]: {decision_full.action_type} (No parking attempted; driver alerted).")
    # EXPERIMENT 3: Non-Monotonic Dynamic Change (Critical Reflection Test)
    print_section("EXPERIMENT 3: The Challenge of Real-Time Dynamic Changes")
    lot_dynamic = ParkingLot()
    lot_dynamic.reset()

    # Agent perceives space S1 is available
    agent.perceive(lot_dynamic)
    print("Time t0: Agent perceives S1 as AVAILABLE and proves CanPark(Car_55, S1).")

    # External event happens between sensing and actuation!
    print("Time t1 (External Event): Another car abruptly takes S1 before Car_55 arrives!")
    lot_dynamic.park("S1")

    # Agent acts on stale logical belief
    stale_decision = LogicDecision(
        action_type="SELECT_SPACE",
        target_space_id="S1",
        target_distance=1.41,
        car_id="Car_55",
        proof_steps=["Stale proof based on t0 perception."]
    )

    act_result = agent.act(stale_decision, lot_dynamic)
    print(f"Time t2 (Actuation): Agent attempts lot.park('S1') -> Result: {'SUCCESS' if act_result else 'COLLISION / REJECTED'}")
    print("Observation: Classical logic assumed static truth (monotonicity), failing when the environment changed dynamically.")
    # CRITICAL REFLECTION SUMMARY
    print_section("CRITICAL REFLECTION: LIMITATIONS OF FORMAL LOGIC IN PARKING")
    reflection = """
    1. The Monotonicity & Closed-World Assumption:
       Classical propositional logic is monotonic: once a fact (e.g., Available(S1)) is derived,
       it remains true. In a real parking garage, availability changes continuously. A space
       proven 'Available' at time t0 may become 'Occupied' at t1, invalidating the plan.

    2. Sensor Latency & Uncertainty:
       Logic requires crisp binary truth values (True or False). In real life, physical sensors
       suffer from sensor noise, calibration errors, and communication lag. First-order logic
       cannot natively quantify probabilities or degrees of belief without probabilistic logic.

    3. Computational Scalability (NP-Hardness in Complex Rules):
       As the number of constraints increases (e.g., EV charging, disabled permits, VIP zones,
       multi-agent reservations), formal theorem proving can scale exponentially, causing
       unacceptable delays for waiting drivers at the entrance gate.
    """
    print(reflection.strip())
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_demonstration()
