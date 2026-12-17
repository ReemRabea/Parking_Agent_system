"""
test_part2_logic.py
===================
Automated Unit Testing & Verification Suite for Part 2: Logic and Formal Agent Modelling.
DUCS5005 Smart Parking Agent - Group Project

Tests:
  1. Test Knowledge Base (KB) operations: tell, retract, ask, query_all.
  2. Test Rule R1 & R2: Available gives CanPark, Occupied gives CannotPark.
  3. Test Rule R3 & R4: Lot full condition triggers LotFull and ActionInformDriver.
  4. Test Rule R5: Nearest available space selection based on Euclidean distance.
  5. Randomized Stress Test: 50 independent trials with random occupancy proving 0% collision rate.
"""

import unittest
import random
from parking_env import ParkingLot, ParkingSpace
from logic_agent import KnowledgeBase, Fact, LogicParkingAgent, LogicDecision


class TestLogicKnowledgeBase(unittest.TestCase):
    def setUp(self):
        self.kb = KnowledgeBase()

    def test_tell_and_ask(self):
        f = Fact("Available", ("S1",))
        self.kb.tell(f)
        self.assertTrue(self.kb.ask("Available", "S1"))
        self.assertFalse(self.kb.ask("Occupied", "S1"))

    def test_retract(self):
        f = Fact("Available", ("S1",))
        self.kb.tell(f)
        self.kb.retract(f)
        self.assertFalse(self.kb.ask("Available", "S1"))

    def test_query_all(self):
        self.kb.tell(Fact("Available", ("S1",)))
        self.kb.tell(Fact("Available", ("S2",)))
        self.kb.tell(Fact("Occupied", ("S3",)))
        avail = self.kb.query_all("Available")
        self.assertEqual(len(avail), 2)


class TestLogicAgentReasoning(unittest.TestCase):
    def setUp(self):
        self.lot = ParkingLot()
        self.agent = LogicParkingAgent()

    def test_r1_and_r2_rules(self):
        # Occupy S1, leave S2 available
        self.lot.park("S1")
        self.agent.perceive(self.lot)
        self.agent.derive_intermediate_rules("Car_1")

        # CanPark should be true for S2, false for S1
        self.assertTrue(self.agent.kb.ask("CanPark", "Car_1", "S2"))
        self.assertTrue(self.agent.kb.ask("CannotPark", "Car_1", "S1"))
        self.assertFalse(self.agent.kb.ask("CanPark", "Car_1", "S1"))

    def test_r3_and_r4_full_lot(self):
        # Manually occupy all spaces
        for sid in self.lot.spaces:
            self.lot.spaces[sid].status = ParkingSpace.OCCUPIED

        decision = self.agent.reason("Car_FullTest", self.lot)
        self.assertEqual(decision.action_type, "INFORM_FULL")
        self.assertIsNone(decision.target_space_id)
        self.assertTrue(self.agent.kb.ask("LotFull"))

    def test_r5_nearest_space_selection(self):
        # Free lot: S1 is at (1, 1), dist = sqrt(2) ~ 1.41 (or closest)
        # S25 is at (1, -1), dist = sqrt(2) ~ 1.41
        decision = self.agent.reason("Car_Nearest", self.lot)
        self.assertEqual(decision.action_type, "SELECT_SPACE")
        self.assertIsNotNone(decision.target_space_id)
        
        # Verify the target space was actually available
        target_space = self.lot.get_space(decision.target_space_id)
        self.assertTrue(target_space.is_available())
        
        # Verify no closer available space was missed
        target_dist = target_space.distance_from(0, 0)
        for s in self.lot.get_available_spaces():
            self.assertGreaterEqual(s.distance_from(0, 0), round(target_dist, 5) - 1e-4)

    def test_perceive_then_reason_without_lot(self):
        """Calling reason(car_id) with lot=None should use the perceived lot and preserve KB edits."""
        self.agent.perceive(self.lot)
        # Simulate reserving S1 and S25 in KB without modifying lot
        for sid in ("S1", "S25"):
            self.agent.kb.retract(Fact("Available", (sid,)))
            self.agent.kb.tell(Fact("Occupied", (sid,)))

        decision = self.agent.reason("Car_NoLotArg")
        self.assertEqual(decision.action_type, "SELECT_SPACE")
        self.assertNotIn(decision.target_space_id, ("S1", "S25"))

    def test_deterministic_tie_breaking_and_goal_predicate(self):
        """Equidistant S1 and S25 should deterministically pick S1 and assert Parked(c, s) on act."""
        decision = self.agent.reason("Car_Det", self.lot)
        self.assertEqual(decision.target_space_id, "S1")
        self.assertTrue(self.agent.act(decision, self.lot))
        self.assertTrue(self.agent.kb.ask("Parked", "Car_Det", "S1"))

    def test_50_randomized_stress_runs(self):
        """Run 50 randomized trials. Collision rate must be exactly 0%."""
        rng = random.Random(42)
        collisions = 0
        total_trials = 50

        for trial in range(total_trials):
            lot = ParkingLot()
            # Random occupancy between 0 and 48
            k = rng.randint(0, 48)
            lot.randomize(k)

            agent = LogicParkingAgent()
            decision = agent.reason(f"Car_{trial}", lot)

            if k == 48:
                # Lot is full, must inform full
                self.assertEqual(decision.action_type, "INFORM_FULL")
            else:
                self.assertEqual(decision.action_type, "SELECT_SPACE")
                chosen_id = decision.target_space_id
                # Chosen space must be available
                self.assertTrue(lot.spaces[chosen_id].is_available(),
                                f"Trial {trial}: Agent assigned occupied space {chosen_id}")
                success = lot.park(chosen_id)
                if not success:
                    collisions += 1

        self.assertEqual(collisions, 0, f"Detected {collisions} collisions during stress test!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
