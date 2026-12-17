طيب@echo off
title DUCS5005 Smart Parking System - Full Project Runner
echo ======================================================================
echo    DUCS5005 Smart Parking Agent - Complete Project Execution
echo ======================================================================

echo.
echo [1/4] Running Part 2: Logic and Formal Agent Modelling...
python logic_agent.py
python test_part2_logic.py

echo.
echo [2/4] Running Part 3: Reactive vs Deliberative A* Architectures...
python AGENTS.py

echo.
echo [3/4] Running Part 4: Multi-Agent Communication & Interaction...
python multi_agent_comm.py

echo.
echo [4/4] Running Part 5: Nature-Inspired Optimization (PSO)...
python pso_optimizer.py

echo.
echo ======================================================================
echo    All project parts executed successfully!
echo    CSV Datasets Generated:
echo      - parking_results.csv (Part 3 architecture trials)
echo      - comm_results.csv    (Part 4 multi-agent communication trials)
echo      - pso_convergence.csv (Part 5 swarm optimization convergence)
echo ======================================================================
pause
