# Smart Parking Agent - Group Project

**Module:** DUCS5005 - Intelligent Agents (Agent Based Systems)  
**Module Leaders:** Dr. Reham Elsheikh, Dr. Sayed Haggag  
**Team Members:**
- Reem Rabea (4241086)
- Hana Sherif (4241268)
- Zeyad Amr Sallam (4241449)

---

An autonomous, multi-agent Smart Parking System developed for **DUCS5005 (Intelligent Agents - Agent Based Systems)**. The project models, tests, and evaluates intelligent agents across five stages:

1. **Part 1:** Agent & Environment Analysis (PEAS & ODESDA taxonomy).
2. **Part 2:** Logic & Formal Agent Modelling (Horn clauses, Knowledge Base, forward chaining).
3. **Part 3:** Agent Architectures (Stateless Reactive Agent vs Deliberative A* Planner).
4. **Part 4:** Multi-Agent Communication & Interaction (FIPA-ACL Request-Reply & Shared Blackboard).
5. **Part 5:** Nature-Inspired Optimization (Particle Swarm Optimization - PSO for multi-criteria allocation).

---

## Project Structure

```text
Agent Project/
|-- parking_env.py             # Shared parking environment: 48 spaces, aisles, sensors & actuators
|-- parking_gui.py             # 2D interactive Pygame visualization with live HUD dashboard
|
|-- logic_agent.py             # Part 2: First-Order Logic Knowledge Base & rule engine
|-- test_part2_logic.py        # Part 2: Unit tests (9 tests, 50 randomized stress trials)
|
|-- AGENTS.py                  # Part 3: Reactive vs. Deliberative A* benchmark (80 paired runs)
|-- parking_results.csv        # Part 3: Experimental dataset across 4 occupancy scenarios
|
|-- multi_agent_comm.py        # Part 4: Multi-Agent System, Request-Reply ACL & Blackboard
|-- comm_results.csv           # Part 4: 20-trial comparison dataset (without vs. with comm)
|
|-- pso_optimizer.py           # Part 5: Particle Swarm Optimization (PSO) for space allocation
|-- pso_convergence.csv        # Part 5: 50-iteration swarm convergence data
|
|-- deliverables/              # Group report, presentation slides, demo video (Demo_video.mp4), and result figures
|
+-- Batch Runners:
    |-- run_gui.bat            # Launch the 2D Pygame simulation
    |-- run_part2.bat          # Run Part 2 logic demo and unit tests
    |-- run_part3.bat          # Run Part 3 architecture benchmark
    |-- run_part4.bat          # Run Part 4 multi-agent communication trials
    |-- run_part5.bat          # Run Part 5 particle swarm optimization
    +-- run_all.bat            # Run Parts 2-5 sequentially
```

---

## Running the Project

### Prerequisites
- Python 3.10+
- Pygame: `pip install pygame`

### 1. Interactive 2D Simulation (Pygame GUI)
```bash
python parking_gui.py
```
- **SPACE:** Arrives a new car. The Logic Agent selects the nearest available stall and animates navigation along the aisles.
- **R:** Removes a random parked car, freeing its space.
- **ESC:** Exits the simulation.

### 2. Part 2: Logic Modelling & Unit Tests
```bash
python logic_agent.py
python test_part2_logic.py
```

### 3. Part 3: Reactive vs. Deliberative A* Comparison
```bash
python AGENTS.py
```

### 4. Part 4: Multi-Agent Communication & Coordination
```bash
python multi_agent_comm.py
```

### 5. Part 5: Nature-Inspired Optimization (PSO)
```bash
python pso_optimizer.py
```

### 6. Run All Benchmarks at Once
```bash
run_all.bat
```

---

## Summary of Results

| Coursework Part | Core Model | Primary Metric | Key Outcome |
|---|---|---|---|
| **Part 1** | Environment & PEAS | Layout & Sensors | 48 stalls, central road + 6 branches |
| **Part 2** | Logic KB & Horn Clauses | Safety & Correctness | **0.0% collision rate** across 50 stress trials |
| **Part 3** | Reactive vs. Deliberative A* | Congestion & Steps | Deliberative uses **32.2% fewer steps** at 95% & 97% load |
| **Part 4** | FIPA-ACL & Blackboard | Conflict Reduction | **100% conflict elimination** (0 vs 20 conflicts), +19.6% efficiency |
| **Part 5** | Particle Swarm Optimization | Multi-Criteria Cost | **1.59% convergence drop**, finds global optimum `S30` (`26.348`) |

---

## References (Harvard Style)

- Albrecht, S.V., Christianos, F. and Schafer, L. (2024) *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches*. Cambridge, MA: MIT Press.
- Clerc, M. and Kennedy, J. (2002) 'The particle swarm-explosion, stability, and convergence in a multidimensional complex space', *IEEE Transactions on Evolutionary Computation*, 6(1), pp. 58-73.
- FIPA (Foundation for Intelligent Physical Agents) (2002) *FIPA ACL Message Structure Specification*. Geneva: IEEE Computer Society.
- Russell, S. and Norvig, P. (2020) *Artificial Intelligence: A Modern Approach*. 4th edn. Hoboken, NJ: Pearson.
- Uhrmacher, A.M. and Weyns, D. (eds.) (2018) *Multi-Agent Systems: Simulation and Applications*. Boca Raton: CRC Press.
- Wooldridge, M. (2009) *An Introduction to MultiAgent Systems*. 2nd edn. Chichester: John Wiley & Sons.
