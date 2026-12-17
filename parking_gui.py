"""
parking_gui.py
==============
2D top-down graphical parking lot simulation using Pygame.

Layout Architecture:
--------------------
- Central Main Road (Horizontal) in the middle where cars start from Entrance at (0,0).
- 3 Branch Roads extending downwards (Lower section) with 4 parking stalls on the Left
  and 4 on the Right of each branch (3 x 8 = 24 spaces).
- 3 Branch Roads extending upwards (Upper section) with 4 parking stalls on the Left
  and 4 on the Right of each branch (3 x 8 = 24 spaces).
- Total = 48 parking spaces (S1 through S48).

Controls
--------
  SPACE      - Arrive a new car (routes through main road & branch to nearest available space)
  R          - Remove a random parked car (frees the space)
  ESC / X    - Quit
"""

import sys
import math
import random

from parking_env import ParkingLot, ParkingSpace
from logic_agent import LogicParkingAgent, Fact

try:
    import pygame
except ImportError:
    print("=" * 60)
    print("  Pygame is not installed.")
    print("  Run: pip install pygame")
    print("=" * 60)
    sys.exit(1)

# COLOUR PALETTE

COL_BG            = (22,  25,  32)     
COL_ROAD          = (42,  45,  54)     
COL_ROAD_MARK_Y   = (240, 195,  55)    
COL_ROAD_MARK_W   = (200, 205, 215)    
COL_ROAD_BORDER   = (85,   90, 105)    
COL_SPACE_AVL     = (32,   92,  58)    
COL_SPACE_OCC     = (125,  38,  42)    
COL_SPACE_BORDER  = (95,  102, 120)    
COL_SPACE_TARGET  = (255, 195,  30)    
COL_CAR_BODY      = (45,  135, 240)    
COL_CAR_PARKED    = (170, 175, 190)    
COL_CAR_WINDOW    = (25,   50,  90)   
COL_ENTRANCE      = (255, 180,  40)    
COL_TEXT          = (240, 240, 245)    
COL_TEXT_MUTED    = (150, 155, 170)  
COL_STATUS_BG     = (16,   18,  24)    
COL_MSG_WARN      = (255,  95,  95)    
COL_MSG_OK        = (85,  245, 135)   

# SCREEN & LAYOUT CONSTANTS
SCREEN_W          = 1240
SCREEN_H          = 780
FPS               = 60

# Central main road (horizontal)
ROAD_MAIN_Y       = 370
ROAD_MAIN_H       = 52

# Branch roads (vertical)
BRANCH_ROAD_W     = 44
BRANCH_CENTERS    = [280, 640, 1000]   

# Parking stall dimensions (stalls sit on Left & Right of vertical branch roads)
SPACE_W           = 76
SPACE_H           = 48

# Car dimensions
CAR_LENGTH        = 50
CAR_WIDTH         = 26
CAR_SPEED         = 5.0

# Status bar
STATUS_H          = 70
STATUS_Y          = SCREEN_H - STATUS_H

# COORDINATE MAPPING


def logical_to_screen(lx: float, ly: float) -> tuple[int, int]:
    """
    Convert a logical coordinate (from ParkingSpace) to pixel centre (sx, sy).

    Entrance is at logical (0, 0) -> (55, ROAD_MAIN_Y).
    Branch 1: lx in (1, 2, 3) -> center x = 280
    Branch 2: lx in (5, 6, 7) -> center x = 640
    Branch 3: lx in (9, 10, 11) -> center x = 1000

    ly == 0: Main road (ROAD_MAIN_Y = 370)
    ly > 0 (Upper rows 1..4):  sy = 370 - 65 - (ly - 1) * 58
    ly < 0 (Lower rows -1..-4): sy = 370 + 65 + (-ly - 1) * 58
    """
    if lx == 0:
        sx = 55
    elif lx in (1, 2, 3):
        sx = 280 + (lx - 2) * 66
    elif lx in (5, 6, 7):
        sx = 640 + (lx - 6) * 66
    elif lx in (9, 10, 11):
        sx = 1000 + (lx - 10) * 66
    else:
        sx = 55 + int(lx * 80)

    if ly == 0:
        sy = ROAD_MAIN_Y
    elif ly > 0:
        sy = ROAD_MAIN_Y - 65 - int((ly - 1) * 58)
    else:
        sy = ROAD_MAIN_Y + 65 + int((-ly - 1) * 58)

    return (sx, sy)


def space_screen_rect(space: ParkingSpace) -> pygame.Rect:
    """Return pixel Rect for a parking space centred on its mapped position."""
    cx, cy = logical_to_screen(space.x, space.y)
    return pygame.Rect(cx - SPACE_W // 2, cy - SPACE_H // 2, SPACE_W, SPACE_H)

# DRAWING FUNCTIONS

def draw_road(surface: pygame.Surface):
    """
    Draw the complete road network:
      1. Main central horizontal road across the middle.
      2. 3 vertical branch roads extending upwards.
      3. 3 vertical branch roads extending downwards.
      4. Yellow center dashes on main road, white dashes on branches.
    """
    # 1. Main Central Road
    main_rect = pygame.Rect(30, ROAD_MAIN_Y - ROAD_MAIN_H // 2, SCREEN_W - 50, ROAD_MAIN_H)
    pygame.draw.rect(surface, COL_ROAD, main_rect)
    # Curbs for main road
    pygame.draw.line(surface, COL_ROAD_BORDER, (30, main_rect.top), (SCREEN_W - 20, main_rect.top), 2)
    pygame.draw.line(surface, COL_ROAD_BORDER, (30, main_rect.bottom), (SCREEN_W - 20, main_rect.bottom), 2)

    # 2. Draw Branch Roads
    for bcx in BRANCH_CENTERS:
        # Upper branch road (from y=95 to main road)
        u_top = 95
        u_rect = pygame.Rect(bcx - BRANCH_ROAD_W // 2, u_top, BRANCH_ROAD_W, ROAD_MAIN_Y - u_top)
        pygame.draw.rect(surface, COL_ROAD, u_rect)
        pygame.draw.line(surface, COL_ROAD_BORDER, (u_rect.left, u_top), (u_rect.left, main_rect.top), 2)
        pygame.draw.line(surface, COL_ROAD_BORDER, (u_rect.right, u_top), (u_rect.right, main_rect.top), 2)

        # Lower branch road (from main road to y=645)
        l_bot = 645
        l_rect = pygame.Rect(bcx - BRANCH_ROAD_W // 2, main_rect.bottom, BRANCH_ROAD_W, l_bot - main_rect.bottom)
        pygame.draw.rect(surface, COL_ROAD, l_rect)
        pygame.draw.line(surface, COL_ROAD_BORDER, (l_rect.left, main_rect.bottom), (l_rect.left, l_bot), 2)
        pygame.draw.line(surface, COL_ROAD_BORDER, (l_rect.right, main_rect.bottom), (l_rect.right, l_bot), 2)

        # Dashed white center line for Upper branch
        uy = u_top + 10
        while uy < main_rect.top - 5:
            pygame.draw.line(surface, COL_ROAD_MARK_W, (bcx, uy), (bcx, uy + 14), 2)
            uy += 24

        # Dashed white center line for Lower branch
        ly = main_rect.bottom + 10
        while ly < l_bot - 5:
            pygame.draw.line(surface, COL_ROAD_MARK_W, (bcx, ly), (bcx, ly + 14), 2)
            ly += 24

    # 3. Yellow dashed center line on Main Central Road
    dash_x = 80
    while dash_x < SCREEN_W - 40:
        # Skip small gap at branch intersections to keep junctions clean
        in_junction = any(abs(dash_x - bcx) < BRANCH_ROAD_W // 2 for bcx in BRANCH_CENTERS)
        if not in_junction:
            pygame.draw.line(surface, COL_ROAD_MARK_Y, (dash_x, ROAD_MAIN_Y), (dash_x + 22, ROAD_MAIN_Y), 2)
        dash_x += 32

    # Branch Labels
    font_lbl = pygame.font.SysFont("consolas", 12, bold=True)
    labels = ["BRANCH 1", "BRANCH 2", "BRANCH 3"]
    for idx, bcx in enumerate(BRANCH_CENTERS):
        t_upper = font_lbl.render(f"^ {labels[idx]} (UP)", True, COL_TEXT_MUTED)
        surface.blit(t_upper, t_upper.get_rect(center=(bcx, 82)))
        t_lower = font_lbl.render(f"v {labels[idx]} (DOWN)", True, COL_TEXT_MUTED)
        surface.blit(t_lower, t_lower.get_rect(center=(bcx, 660)))


def draw_entrance(surface: pygame.Surface):
    """Draw entrance gateway at the start of the central main road."""
    ex, ey = logical_to_screen(0, 0)
    gate_rect = pygame.Rect(ex - 35, ey - 22, 60, 44)
    pygame.draw.rect(surface, COL_ENTRANCE, gate_rect, border_radius=6)
    pygame.draw.rect(surface, (255, 240, 150), gate_rect, width=2, border_radius=6)

    font_b = pygame.font.SysFont("consolas", 11, bold=True)
    lbl = font_b.render("ENTER", True, (30, 30, 30))
    surface.blit(lbl, lbl.get_rect(center=(gate_rect.centerx, gate_rect.centery - 6)))

    # Direction arrow
    font_arr = pygame.font.SysFont("consolas", 14, bold=True)
    arr = font_arr.render("->", True, (30, 30, 30))
    surface.blit(arr, arr.get_rect(center=(gate_rect.centerx, gate_rect.centery + 9)))


def draw_space(surface: pygame.Surface, space: ParkingSpace, is_target: bool):
    """Draw one parking stall with state color, space ID, and borders."""
    rect = space_screen_rect(space)

    if is_target:
        fill = COL_SPACE_TARGET
        border_col = (255, 240, 160)
        border_w = 3
    elif space.is_available():
        fill = COL_SPACE_AVL
        border_col = COL_SPACE_BORDER
        border_w = 1
    else:
        fill = COL_SPACE_OCC
        border_col = (150, 60, 65)
        border_w = 1

    pygame.draw.rect(surface, fill, rect, border_radius=5)
    pygame.draw.rect(surface, border_col, rect, width=border_w, border_radius=5)

    # Space ID Label
    font_id = pygame.font.SysFont("consolas", 14, bold=True)
    text_col = (20, 20, 20) if is_target else COL_TEXT
    lbl = font_id.render(space.space_id, True, text_col)
    surface.blit(lbl, lbl.get_rect(center=(rect.centerx, rect.top + 13)))

    # Status tag
    font_st = pygame.font.SysFont("consolas", 9, bold=True)
    st_text = "AVL" if space.is_available() else "OCC"
    st_col = (30, 30, 30) if is_target else ((190, 255, 190) if space.is_available() else (255, 190, 190))
    slbl = font_st.render(st_text, True, st_col)
    surface.blit(slbl, slbl.get_rect(center=(rect.centerx, rect.bottom - 11)))


def draw_parked_car(surface: pygame.Surface, space: ParkingSpace):
    """
    Draw a stationary parked car inside an occupied stall.
    Stalls are horizontal, so parked cars are oriented horizontally.
    """
    cx, cy = logical_to_screen(space.x, space.y)
    car_rect = pygame.Rect(cx - CAR_LENGTH // 2, cy - CAR_WIDTH // 2, CAR_LENGTH, CAR_WIDTH)

    # Body
    pygame.draw.rect(surface, COL_CAR_PARKED, car_rect, border_radius=6)
    # Windshield / Roof
    win_rect = pygame.Rect(car_rect.x + 12, car_rect.y + 4, car_rect.width - 24, car_rect.height - 8)
    pygame.draw.rect(surface, (90, 95, 110), win_rect, border_radius=3)

    # Wheels (top & bottom edges)
    wr = 3
    for wx in (car_rect.left + 8, car_rect.right - 8):
        pygame.draw.circle(surface, (40, 40, 45), (wx, car_rect.top + 2), wr)
        pygame.draw.circle(surface, (40, 40, 45), (wx, car_rect.bottom - 2), wr)

    # Headlights facing the road aisle:
    # Left stalls (x in 1, 5, 9) face road to the right.
    # Right stalls (x in 3, 7, 11) face road to the left.
    hl_col = (255, 255, 180)
    if space.x in (1, 5, 9):
        pygame.draw.circle(surface, hl_col, (car_rect.right - 2, car_rect.top + 5), 2)
        pygame.draw.circle(surface, hl_col, (car_rect.right - 2, car_rect.bottom - 5), 2)
    else:
        pygame.draw.circle(surface, hl_col, (car_rect.left + 2, car_rect.top + 5), 2)
        pygame.draw.circle(surface, hl_col, (car_rect.left + 2, car_rect.bottom - 5), 2)


def draw_moving_car(surface: pygame.Surface, x: float, y: float, vx: float, vy: float):
    """
    Draw moving car sprite, dynamically oriented according to its velocity vector.
    """
    # Moving horizontally along main road or into stall
    if abs(vx) >= abs(vy):
        w, h = CAR_LENGTH, CAR_WIDTH
        car_rect = pygame.Rect(int(x) - w // 2, int(y) - h // 2, w, h)
        pygame.draw.rect(surface, COL_CAR_BODY, car_rect, border_radius=6)

        # Windshield
        win_rect = pygame.Rect(car_rect.x + 12, car_rect.y + 4, car_rect.width - 24, car_rect.height - 8)
        pygame.draw.rect(surface, COL_CAR_WINDOW, win_rect, border_radius=3)

        # Wheels
        for wx in (car_rect.left + 8, car_rect.right - 8):
            pygame.draw.circle(surface, (30, 30, 35), (wx, car_rect.top + 2), 3)
            pygame.draw.circle(surface, (30, 30, 35), (wx, car_rect.bottom - 2), 3)

        # Headlights in direction of movement
        hl_col = (255, 255, 180)
        if vx >= 0:
            pygame.draw.circle(surface, hl_col, (car_rect.right - 2, car_rect.top + 5), 3)
            pygame.draw.circle(surface, hl_col, (car_rect.right - 2, car_rect.bottom - 5), 3)
        else:
            pygame.draw.circle(surface, hl_col, (car_rect.left + 2, car_rect.top + 5), 3)
            pygame.draw.circle(surface, hl_col, (car_rect.left + 2, car_rect.bottom - 5), 3)

    # Moving vertically along branch road
    else:
        w, h = CAR_WIDTH, CAR_LENGTH
        car_rect = pygame.Rect(int(x) - w // 2, int(y) - h // 2, w, h)
        pygame.draw.rect(surface, COL_CAR_BODY, car_rect, border_radius=6)

        # Windshield
        win_rect = pygame.Rect(car_rect.x + 4, car_rect.y + 12, car_rect.width - 8, car_rect.height - 24)
        pygame.draw.rect(surface, COL_CAR_WINDOW, win_rect, border_radius=3)

        # Wheels
        for wy in (car_rect.top + 8, car_rect.bottom - 8):
            pygame.draw.circle(surface, (30, 30, 35), (car_rect.left + 2, wy), 3)
            pygame.draw.circle(surface, (30, 30, 35), (car_rect.right - 2, wy), 3)

        # Headlights in direction of movement
        hl_col = (255, 255, 180)
        if vy >= 0:
            pygame.draw.circle(surface, hl_col, (car_rect.left + 5, car_rect.bottom - 2), 3)
            pygame.draw.circle(surface, hl_col, (car_rect.right - 5, car_rect.bottom - 2), 3)
        else:
            pygame.draw.circle(surface, hl_col, (car_rect.left + 5, car_rect.top + 2), 3)
            pygame.draw.circle(surface, hl_col, (car_rect.right - 5, car_rect.top + 2), 3)


def draw_status_bar(surface: pygame.Surface, lot: ParkingLot,
                    target_id: str, message: str, msg_colour: tuple):
    """Draw bottom information and metrics dashboard."""
    bar_rect = pygame.Rect(0, STATUS_Y, SCREEN_W, STATUS_H)
    pygame.draw.rect(surface, COL_STATUS_BG, bar_rect)
    pygame.draw.line(surface, (60, 65, 80), (0, STATUS_Y), (SCREEN_W, STATUS_Y), 2)

    font_main = pygame.font.SysFont("consolas", 15, bold=True)
    font_sub  = pygame.font.SysFont("consolas", 13)

    # 1. Capacity counts
    avl = lot.available_count()
    occ = lot.occupied_count()
    total = len(lot.spaces)
    counts_str = f"Spaces: {total}   |   Available: {avl}   |   Occupied: {occ}"
    surface.blit(font_main.render(counts_str, True, COL_TEXT), (25, STATUS_Y + 12))

    # 2. Selected target space
    target_space = lot.spaces.get(target_id)
    if target_space:
        dist = target_space.distance_from(*lot.ENTRANCE)
        target_str = f"Target Space: {target_id} (Dist: {dist:.2f})"
        t_col = COL_SPACE_TARGET
    else:
        target_str = "Target Space: None"
        t_col = COL_TEXT_MUTED
    surface.blit(font_main.render(target_str, True, t_col), (600, STATUS_Y + 12))

    # 3. Message / status event
    if message:
        surface.blit(font_sub.render(f"Status: {message}", True, msg_colour), (25, STATUS_Y + 40))

    # 4. Keyboard Shortcuts Hint
    hint = "[SPACE] Arrive Car   |   [R] Remove Car   |   [ESC] Quit"
    h_lbl = pygame.font.SysFont("consolas", 12).render(hint, True, COL_TEXT_MUTED)
    surface.blit(h_lbl, (SCREEN_W - h_lbl.get_width() - 25, STATUS_Y + 40))


def draw_title(surface: pygame.Surface):
    """Draw top header title."""
    font = pygame.font.SysFont("consolas", 20, bold=True)
    title_txt = "SMART PARKING SYSTEM - 48 SPACES WITH CENTRAL MAIN ROAD"
    lbl = font.render(title_txt, True, COL_TEXT)
    surface.blit(lbl, (SCREEN_W // 2 - lbl.get_width() // 2, 14))

# ANIMATION PATH PLANNER

def build_path(target_space: ParkingSpace) -> list[tuple[int, int]]:
    """
    Generate realistic driving waypoints from entrance to target space:
      1. Start at Entrance gate on central main road: (55, ROAD_MAIN_Y).
      2. Drive along the main road to the branch turn: (branch_cx, ROAD_MAIN_Y).
      3. Turn into the branch road and drive vertically to stall level: (branch_cx, dest_y).
      4. Turn left/right into the parking stall: (dest_x, dest_y).
    """
    dest_x, dest_y = logical_to_screen(target_space.x, target_space.y)

    # Determine which of the 3 branch columns
    if target_space.x in (1, 3):
        bcx = 280
    elif target_space.x in (5, 7):
        bcx = 640
    else:
        bcx = 1000

    start        = (55, ROAD_MAIN_Y)
    branch_turn  = (bcx, ROAD_MAIN_Y)
    stall_aisle  = (bcx, dest_y)
    stall_spot   = (dest_x, dest_y)

    return [start, branch_turn, stall_aisle, stall_spot]

# MovingCar CLASS

class MovingCar:
    """Car entity navigating waypoints to its assigned stall."""

    def __init__(self, path: list[tuple[int, int]], target_space_id: str):
        self.path = path
        self.target_space_id = target_space_id
        self.waypoint_index = 0
        self.x = float(path[0][0])
        self.y = float(path[0][1])
        self.vx = 1.0
        self.vy = 0.0
        self._arrived = False

    def move(self):
        if self._arrived:
            return

        tx, ty = self.path[self.waypoint_index]
        dx = tx - self.x
        dy = ty - self.y
        dist = math.sqrt(dx * dx + dy * dy)

        if dist < CAR_SPEED:
            self.x = float(tx)
            self.y = float(ty)
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.path):
                self._arrived = True
        else:
            self.vx = dx / dist
            self.vy = dy / dist
            self.x += CAR_SPEED * self.vx
            self.y += CAR_SPEED * self.vy

    def arrived(self) -> bool:
        return self._arrived

    def draw(self, surface: pygame.Surface):
        draw_moving_car(surface, self.x, self.y, self.vx, self.vy)

# MAIN APPLICATION LOOP

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Smart Parking Simulation - 48 Spaces (Central Main Road)")
    clock = pygame.time.Clock()

    lot = ParkingLot()
    logic_agent = LogicParkingAgent("GUI_LogicAgent")
    car_counter = 0

    moving_car: MovingCar | None = None
    target_id = ""
    message = "System ready. Press SPACE to arrive a car via Logic Agent."
    msg_colour = COL_TEXT

    # Spaces reserved by a car in transit
    reserved_ids: set[str] = set()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                
                if event.key == pygame.K_SPACE:
                    if moving_car is not None:
                        message = "Please wait - a car is currently parking..."
                        msg_colour = COL_MSG_WARN
                    else:
                        car_counter += 1
                        car_id = f"Car_{car_counter}"

                        # Step 1: Logic Agent perceives the environment into its KB
                        logic_agent.perceive(lot)

                        # Exclude spaces currently reserved by in-transit cars
                        for res_id in reserved_ids:
                            logic_agent.kb.retract(Fact("Available", (res_id,)))
                            logic_agent.kb.tell(Fact("Occupied", (res_id,)))

                        # Step 2: Logic Agent reasons formally over Horn Clauses using current KB
                        decision = logic_agent.reason(car_id)

                        if decision.action_type == "INFORM_FULL":
                            message = "[Rule R4] LOT FULL - Driver informed: No spaces available!"
                            msg_colour = COL_MSG_WARN
                            target_id = ""
                            print(f"\n[LOGIC AGENT] {decision.proof_steps[-1]}")
                        elif decision.action_type == "SELECT_SPACE" and decision.target_space_id:
                            chosen = lot.spaces[decision.target_space_id]
                            path = build_path(chosen)
                            moving_car = MovingCar(path, chosen.space_id)
                            target_id = chosen.space_id
                            reserved_ids.add(chosen.space_id)
                            dist = decision.target_distance or 0.0
                            message = f"[Rule R5] Logic assigned {chosen.space_id} (CanPark & Nearest, Dist: {dist:.2f})"
                            msg_colour = COL_MSG_OK
                            print(f"\n[LOGIC AGENT] Formal Inference for {car_id}:")
                            for step in decision.proof_steps:
                                print(f"  -> {step}")

                elif event.key == pygame.K_r:
                    occupied = lot.get_occupied_spaces()
                    if occupied:
                        freed = random.choice(occupied)
                        lot.free(freed.space_id)
                        reserved_ids.discard(freed.space_id)
                        message = f"{freed.space_id} is now free"
                        msg_colour = COL_MSG_OK
                        print(f"[ENV] Car departed from {freed.space_id}")
                    else:
                        message = "No parked cars to remove"
                        msg_colour = COL_MSG_WARN
                elif event.key == pygame.K_ESCAPE:
                    running = False
        if moving_car is not None:
            moving_car.move()
            if moving_car.arrived():
                reserved_ids.discard(moving_car.target_space_id)
                success = lot.park(moving_car.target_space_id)
                if success:
                    message = f"Car parked successfully in {moving_car.target_space_id} [OK]"
                    msg_colour = COL_MSG_OK
                    print(f"[ENV] Car parked in {moving_car.target_space_id}")
                else:
                    message = f"ERROR: Space {moving_car.target_space_id} was already taken!"
                    msg_colour = COL_MSG_WARN

                target_id = ""
                moving_car = None
        screen.fill(COL_BG)

        draw_title(screen)
        draw_road(screen)
        draw_entrance(screen)
        for space in lot.spaces.values():
            is_target = (space.space_id == target_id)
            draw_space(screen, space, is_target)
            if not space.is_available() and space.space_id not in reserved_ids:
                draw_parked_car(screen, space)
        if moving_car is not None:
            moving_car.draw(screen)
        draw_status_bar(screen, lot, target_id, message, msg_colour)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    print("[GUI] Window closed.")


if __name__ == "__main__":
    main()
