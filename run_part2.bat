@echo off
title Part 2 - Logic and Formal Agent Modelling
echo ======================================================================
echo    Running Part 2: Logic Engine & Automated Unit Tests
echo ======================================================================
python logic_agent.py
echo.
echo Running Unit & Stress Tests:
python test_part2_logic.py
pause
