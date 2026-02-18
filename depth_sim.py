import pygame
import numpy as np
import random
import cv2

try:
    import freenect
    KINECT_AVAILABLE = True
except ImportError:
    KINECT_AVAILABLE = False
    print("[WARNING] freenect not found — falling back to random noise terrain.")

# --- 1. CONFIGURATION & CONSTANTS ---
WIDTH, HEIGHT = 1000, 800
FPS = 30
GRID_SCALE = 10
GRID_W, GRID_H = WIDTH // GRID_SCALE, HEIGHT // GRID_SCALE

# Colors
COLOR_WATER, COLOR_SAND = (0, 105, 148), (194, 178, 128)
COLOR_GRASS, COLOR_MOUNTAIN = (34, 139, 34), (102, 92, 88)
COLOR_SNOW, COLOR_BERRY = (240, 240, 250), (220, 20, 60)
COLOR_STONE, COLOR_TREE = (50, 50, 50), (10, 60, 10)
COLOR_WOOD, COLOR_HOUSE = (139, 69, 19), (138, 84, 63)
COLOR_VILLAGE_CENTER = (145, 61, 0)
COLOR_GOAT_WILD, COLOR_GOAT_TAME = (230, 219, 190), (134, 138, 136)

# Timing
DAY_LENGTH_SEC, NIGHT_LENGTH_SEC = 60, 10
FULL_DAY_LEN = DAY_LENGTH_SEC + NIGHT_LENGTH_SEC
GOAT_MAX_AGE_SEC = 10 * FULL_DAY_LEN

# Tuning
AGENT_RADIUS = 4
MAX_SPEED_CARRY = 2.4
MAX_SPEED_EMPTY = 3.8

FOOD_TO_SPAWN = 10
DAILY_FOOD_CONSUMPTION = 0.5
GOAT_DAILY_FOOD_CONSUMPTION = 0.25

COST_NEW_HOUSE_STONE, COST_NEW_HOUSE_WOOD = 15, 8

GOATS_PER_HOUSE = 3
GOAT_SLAUGHTER_FOOD = 10

# --- RESOURCE RESPAWN RATES ---
STONE_RESPAWN_RATE_STONE_BIOME = 0.04
STONE_RESPAWN_RATE_MOUNTAIN_BIOME = 0.01
BERRY_RESPAWN_RATE_GRASS = 0.03
WOOD_RESPAWN_RATE_GRASS = 0.01
GOAT_SPAWN_RATE_MOUNTAIN = 0.005

# --- KINECT DEPTH → HEIGHT MAPPING ---
# The Kinect returns closer objects as LOW depth values (0 = very close).
# We INVERT so that closer (higher physical surface) → higher terrain height.
# Tweak KINECT_DEPTH_INVERT if you want closer = lower instead.
KINECT_DEPTH_INVERT = True   # True: close = mountain, far = water
KINECT_SMOOTH_SIGMA = 2      # Gaussian blur radius applied to depth before use (0 = off)

# --- DEBUG ---
# Shows a small OpenCV window with a live colourised depth feed every frame.
DEBUG_SHOW_DEPTH = True
DEBUG_DEPTH_SCALE = 0.35     # Scale factor for the preview window (1.0 = full 640×480)

# --- LIVE KINECT UPDATES ---
# When True, the height map is updated from the Kinect every N frames automatically.
# Water flow and resources only rebuild when you press R (too expensive to do every frame).
KINECT_LIVE_UPDATE = True
KINECT_UPDATE_EVERY_N_FRAMES = 6   # ~5 fps depth updates at FPS=30; raise if it feels sluggish


# ---------------------------------------------------------------------------
# Kinect helpers
# ---------------------------------------------------------------------------

def poll_kinect_raw():
    """
    Grabs one raw depth frame from the Kinect.
    Returns a float32 (480, 640) array in [0, 255], or None on failure.
    """
    if not KINECT_AVAILABLE:
        return None

    try:
        depth, _ = freenect.sync_get_depth()   # uint16, shape (480, 640), range 0-2047
    except Exception as e:
        print(f"[Kinect] Capture error: {e}")
        return None

    # Clip to 10-bit then shift to 8-bit
    np.clip(depth, 0, 2**10 - 1, depth)
    depth = (depth >> 2).astype(np.float32)  # 0-255

    # Optional smoothing
    if KINECT_SMOOTH_SIGMA > 0:
        ksize = KINECT_SMOOTH_SIGMA * 6 + 1
        depth = cv2.GaussianBlur(depth, (ksize, ksize), KINECT_SMOOTH_SIGMA)

    return depth


def depth_to_debug_surface(depth):
    """
    Converts a raw depth frame (float32 H×W, 0-255) into a small pygame.Surface
    using a Jet-style colormap, ready to blit as an overlay.
    Returns a pygame.Surface or None.
    """
    if depth is None:
        return None

    pw = int(640 * DEBUG_DEPTH_SCALE)
    ph = int(480 * DEBUG_DEPTH_SCALE)

    # Jet colormap via cv2 (BGR), then resize
    coloured = cv2.applyColorMap(depth.astype(np.uint8), cv2.COLORMAP_JET)
    small = cv2.resize(coloured, (pw, ph), interpolation=cv2.INTER_LINEAR)

    # cv2 is BGR; pygame needs RGB — then swapaxes so shape is (W, H, 3)
    small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return pygame.surfarray.make_surface(small_rgb.swapaxes(0, 1))


def depth_to_height_map(depth, grid_w, grid_h):
    """
    Converts a raw depth frame (float32, 0-255) into a normalised height map
    of shape (grid_w, grid_h) with values in [0, 100].
    """
    d = depth.copy()
    if KINECT_DEPTH_INVERT:
        d = 255.0 - d

    # Resize: cv2 wants (width, height), returns (height, width)
    resized = cv2.resize(d, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)

    mn, mx = resized.min(), resized.max()
    if mx > mn:
        resized = (resized - mn) / (mx - mn) * 100.0
    else:
        resized[:] = 50.0

    return resized.T.astype(np.float32)   # → (grid_w, grid_h)


def capture_kinect_height_map(grid_w, grid_h):
    """Convenience wrapper: poll one frame and convert to height map."""
    raw = poll_kinect_raw()
    if raw is None:
        return None
    return depth_to_height_map(raw, grid_w, grid_h)



def fallback_height_map(grid_w, grid_h):
    """Generates a simple random height map when Kinect is unavailable."""
    try:
        from noise import pnoise2
        scale, seed = 40.0, np.random.randint(0, 100)
        hmap = np.zeros((grid_w, grid_h), dtype=np.float32)
        for x in range(grid_w):
            for y in range(grid_h):
                val = pnoise2(
                    x / scale, y / scale,
                    octaves=6, persistence=0.5, lacunarity=2.0,
                    repeatx=grid_w, repeaty=grid_h, base=seed,
                )
                hmap[x, y] = (val + 1) * 50
        return hmap
    except ImportError:
        # Pure-numpy fallback: random smooth noise via gaussian blur
        raw = np.random.rand(grid_w, grid_h).astype(np.float32) * 100
        raw = cv2.GaussianBlur(raw, (31, 31), 10)
        mn, mx = raw.min(), raw.max()
        return (raw - mn) / (mx - mn) * 100.0


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------

class Terrain:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.height_map = np.zeros((w, h), dtype=np.float32)
        self.water_map = np.zeros((w, h), dtype=bool)
        self.regenerate()

    def regenerate(self):
        """
        Try to get height data from the Kinect.
        Falls back to Perlin / random noise if unavailable.
        Also recalculates water flow.
        """
        hmap = capture_kinect_height_map(self.w, self.h)
        if hmap is None:
            print("[Terrain] Using fallback height map (no Kinect data).")
            hmap = fallback_height_map(self.w, self.h)
        else:
            print("[Terrain] Height map loaded from Kinect.")

        self.height_map = hmap
        self.water_map.fill(False)
        for _ in range(random.randint(2, 4)):
            self._flow_water(random.randint(0, self.w - 1), random.randint(0, self.h - 1))

    def _flow_water(self, x, y):
        stack, visited = [(x, y)], set()
        while stack:
            cx, cy = stack.pop()
            if (cx, cy) in visited:
                continue
            visited.add((cx, cy))
            self.water_map[cx, cy] = True
            curr_h = self.height_map[cx, cy]
            for nx, ny in [(cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)]:
                if 0 <= nx < self.w and 0 <= ny < self.h:
                    if self.height_map[nx, ny] <= curr_h and not self.water_map[nx, ny]:
                        stack.append((nx, ny))

    def get_biome(self, x, y):
        if self.water_map[x, y]:
            return "WATER"
        h = self.height_map[x, y]
        return "STONE" if h < 40 else "GRASS" if h < 60 else "MOUNTAIN"


# ---------------------------------------------------------------------------
# HiveMind
# ---------------------------------------------------------------------------

class HiveMind:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.grid = np.zeros((w, h), dtype=int)
        self.claims = set()
        self.houses, self.home_flow_field = [], np.zeros((w, h))

    def update_flow_field(self):
        self.home_flow_field.fill(0)
        queue, visited = [], set()
        for hx, hy in self.houses:
            self.home_flow_field[hx, hy] = 100
            queue.append((hx, hy, 100))
            visited.add((hx, hy))
        head = 0
        while head < len(queue):
            cx, cy, val = queue[head]
            head += 1
            if val <= 1:
                continue
            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.w and 0 <= ny < self.h and (nx, ny) not in visited:
                    self.home_flow_field[nx, ny] = val - 1
                    visited.add((nx, ny))
                    queue.append((nx, ny, val - 1))


# ---------------------------------------------------------------------------
# Goat
# ---------------------------------------------------------------------------

class Goat:
    def __init__(self, x, y):
        self.pos = np.array([float(x), float(y)])
        self.vel = np.random.randn(2) * 0.5
        self.domesticated = False
        self.age = 0
        self.alive = True
        self.target_home = None
        self.assigned_house = None

    def tame(self, house_grid):
        self.domesticated = True
        self.assigned_house = tuple(house_grid)
        self.target_home = np.array(
            [(house_grid[0] + 0.5) * GRID_SCALE, (house_grid[1] + 0.5) * GRID_SCALE],
            dtype=float,
        )

    def update(self, terrain, dt):
        if not self.alive:
            return
        self.age += dt
        if self.age > GOAT_MAX_AGE_SEC:
            self.alive = False
            return
        if not self.domesticated:
            self.vel += np.random.randn(2) * 0.1
        else:
            d_vec = self.target_home - self.pos
            dist = np.linalg.norm(d_vec)
            self.vel = (d_vec / (dist + 1e-6)) * 1.5 if dist > 40 else self.vel + np.random.randn(2) * 0.2
        mag = np.linalg.norm(self.vel)
        if mag > 1.0:
            self.vel = (self.vel / mag) * 1.0
        next_p = self.pos + self.vel
        gx, gy = int(next_p[0] // GRID_SCALE), int(next_p[1] // GRID_SCALE)
        if 0 <= gx < GRID_W and 0 <= gy < GRID_H and not terrain.water_map[gx, gy]:
            self.pos = next_p
        else:
            self.vel *= -1
        self.pos = np.clip(self.pos, 0, [WIDTH, HEIGHT])


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    def __init__(self, x, y, family_color, home_loc):
        self.pos = np.array([float(x), float(y)])
        self.vel, self.acc = np.random.randn(2), np.zeros(2)
        self.color = family_color
        self.home = np.array([float(home_loc[0]), float(home_loc[1])])

        self.state = "SCOUT"
        self.carrying = None
        self.target_coord = None
        self.target_kind = None
        self.alive = True
        self.stuck_timer = 0

        self.delivered = None
        self.food_bonus = 0

    def _home_grid(self):
        return (int(self.home[0] // GRID_SCALE), int(self.home[1] // GRID_SCALE))

    def _choose_house_for_goat(self, goat, hive, goat_counts):
        preferred = self._home_grid()
        if preferred in goat_counts and goat_counts[preferred] < GOATS_PER_HOUSE:
            return preferred
        best, best_d2 = None, float("inf")
        for hx, hy in hive.houses:
            key = (hx, hy)
            if goat_counts.get(key, 0) >= GOATS_PER_HOUSE:
                continue
            cx = (hx + 0.5) * GRID_SCALE
            cy = (hy + 0.5) * GRID_SCALE
            dx = goat.pos[0] - cx
            dy = goat.pos[1] - cy
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best = key
        return best

    def update(self, terrain, hive, all_agents, goats, goat_counts, food_stock, stone_stock, wood_stock):
        if not self.alive:
            return
        gx, gy = int(self.pos[0] // GRID_SCALE), int(self.pos[1] // GRID_SCALE)

        if np.linalg.norm(self.vel) < 0.2:
            self.stuck_timer += 1
            if self.stuck_timer > 15:
                angle = random.uniform(0, 2 * np.pi)
                self.pos += np.array([np.cos(angle), np.sin(angle)]) * 15
                self.stuck_timer = 0
        else:
            self.stuck_timer = 0

        for g in goats:
            if g.alive and (not g.domesticated) and np.linalg.norm(self.pos - g.pos) < 20:
                house = self._choose_house_for_goat(g, hive, goat_counts)
                if house is None:
                    g.alive = False
                    self.food_bonus += GOAT_SLAUGHTER_FOOD
                else:
                    g.tame(house)
                    goat_counts[house] = goat_counts.get(house, 0) + 1

        if self.state != "RETURN":
            self.acc += np.random.randn(2) * 0.9
            for other in all_agents:
                d = np.linalg.norm(self.pos - other.pos)
                if 0 < d < 15:
                    self.acc += (self.pos - other.pos) / (d + 0.1) * 2.0

        in_water = terrain.water_map[gx, gy] if (0 <= gx < GRID_W and 0 <= gy < GRID_H) else False
        active_max_speed = MAX_SPEED_CARRY if self.carrying else MAX_SPEED_EMPTY

        if self.state == "SCOUT":
            found = self.scan(hive, gx, gy, food_stock, stone_stock, wood_stock)
            if found is not None:
                tx, ty, kind = found
                self.target_coord = (tx, ty)
                self.target_kind = kind
                hive.claims.add((tx, ty))
                self.state = "GATHER"

        elif self.state == "GATHER":
            if not self.target_coord:
                self.state = "SCOUT"
            else:
                tx, ty = self.target_coord
                if hive.grid[tx, ty] == 0:
                    if (tx, ty) in hive.claims:
                        hive.claims.remove((tx, ty))
                    self.target_coord = None
                    self.target_kind = None
                    self.state = "SCOUT"
                    return
                target_px = np.array([tx * GRID_SCALE + 0.5 * GRID_SCALE, ty * GRID_SCALE + 0.5 * GRID_SCALE])
                desired = target_px - self.pos
                self.acc += (desired / (np.linalg.norm(desired) + 0.1)) * active_max_speed
                if np.linalg.norm(self.pos - target_px) < 15:
                    self.harvest(hive, tx, ty)

        elif self.state == "RETURN":
            desired = self.home - self.pos
            self.acc += (desired / (np.linalg.norm(desired) + 0.1)) * active_max_speed
            if np.linalg.norm(self.pos - self.home) < 25 and self.carrying:
                self.delivered = self.carrying
                self.carrying = None
                self.state = "SCOUT"
                angle = random.uniform(0, 2 * np.pi)
                self.pos += np.array([np.cos(angle), np.sin(angle)]) * 15

        self.vel += self.acc
        curr_limit = active_max_speed * (0.4 if in_water else 1.0)
        mag = np.linalg.norm(self.vel)
        if mag > curr_limit:
            self.vel = (self.vel / mag) * curr_limit
        self.pos += self.vel
        self.acc *= 0
        self.pos = np.clip(self.pos, 0, [WIDTH, HEIGHT])

    def scan(self, hive, gx, gy, food_stock, stone_stock, wood_stock):
        need_ratio = {
            "FOOD": food_stock / max(FOOD_TO_SPAWN, 1),
            "STONE": stone_stock / max(COST_NEW_HOUSE_STONE, 1),
            "WOOD": wood_stock / max(COST_NEW_HOUSE_WOOD, 1),
        }
        priority = sorted(need_ratio.keys(), key=lambda k: need_ratio[k])
        most_needed = priority[0]

        def find_best(kind, r):
            best, best_d2 = None, float("inf")
            for x in range(gx - r, gx + r + 1):
                for y in range(gy - r, gy + r + 1):
                    if not (0 <= x < GRID_W and 0 <= y < GRID_H):
                        continue
                    if (x, y) in hive.claims:
                        continue
                    cell = hive.grid[x, y]
                    ok = (cell == 1) if kind == "WOOD" else (cell == 2) if kind == "FOOD" else (cell == 3)
                    if not ok:
                        continue
                    d2 = (x - gx) ** 2 + (y - gy) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (x, y)
            return best

        for kind in priority:
            spot = find_best(kind, 18)
            if spot:
                x, y = spot
                return (x, y, "WOOD" if kind == "WOOD" else "BERRY" if kind == "FOOD" else "STONE")

        spot = find_best(most_needed, 70)
        if spot:
            x, y = spot
            return (x, y, "WOOD" if most_needed == "WOOD" else "BERRY" if most_needed == "FOOD" else "STONE")
        return None

    def harvest(self, hive, tx, ty):
        res = hive.grid[tx, ty]
        self.carrying = {1: "WOOD", 2: "BERRY", 3: "STONE"}.get(res)
        if self.carrying:
            hive.grid[tx, ty] = 0
            hive.claims.discard((tx, ty))
            self.state, self.target_coord, self.target_kind = "RETURN", None, None
        else:
            hive.claims.discard((tx, ty))
            self.state, self.target_coord, self.target_kind = "SCOUT", None, None


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

class Simulation:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Village Sim — Kinect Terrain  [R = rescan Kinect]")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 14, True)
        self.small_font = pygame.font.SysFont("Arial", 12)

        self.terrain = Terrain(GRID_W, GRID_H)
        self.hive = HiveMind(GRID_W, GRID_H)
        self.agents, self.goats, self.food, self.stone, self.wood = [], [], 15, 0, 0

        self.village_center_grid = (GRID_W // 2, GRID_H // 2)
        self.hive.houses.append(self.village_center_grid)
        self.hive.grid[self.village_center_grid] = 6
        self.hive.update_flow_field()

        self.goat_counts = {tuple(self.village_center_grid): 0}
        self.sim_speed, self.paused, self.day_timer, self.is_night = 1, False, 0, False
        self.kinect_status = "Kinect LIVE" if KINECT_AVAILABLE else "No Kinect (fallback)"
        self._frame_counter = 0
        self._depth_surface = None   # pygame.Surface of latest depth frame for debug overlay

        for _ in range(6):
            self.spawn_agent(self.village_center_grid)
        self.spawn_resources()

    # ------------------------------------------------------------------
    def rescan_kinect(self):
        """
        Re-capture depth from the Kinect and rebuild the terrain in-place.
        Resets the resource grid and water map; agents keep their positions.
        """
        print("[Simulation] Rescanning Kinect depth…")
        self.terrain.regenerate()
        # Clear resource grid (keep house/village markers)
        for x in range(GRID_W):
            for y in range(GRID_H):
                if self.hive.grid[x, y] not in (5, 6):
                    self.hive.grid[x, y] = 0
        self.hive.claims.clear()
        # Reset agent targets so they re-scout on the new terrain
        for a in self.agents:
            a.state = "SCOUT"
            a.target_coord = None
            a.target_kind = None
            a.carrying = None
        self.spawn_resources()
        print("[Simulation] Terrain updated from Kinect.")

    # ------------------------------------------------------------------
    def spawn_agent(self, loc_grid):
        angle = random.uniform(0, 6.28)
        dist = random.uniform(25, 40)
        wx = (loc_grid[0] * GRID_SCALE) + np.cos(angle) * dist
        wy = (loc_grid[1] * GRID_SCALE) + np.sin(angle) * dist
        col = (random.randint(150, 250), random.randint(100, 200), 50)
        home_px = ((loc_grid[0] + 0.5) * GRID_SCALE, (loc_grid[1] + 0.5) * GRID_SCALE)
        self.agents.append(Agent(wx, wy, col, home_px))

    def build_house(self):
        cx, cy = self.village_center_grid
        for r in range(4, 40):
            steps = int(2 * 3.14 * r)
            for i in range(steps):
                angle = (i / steps) * 6.28
                bx, by = int(cx + np.cos(angle) * r), int(cy + np.sin(angle) * r)
                if 0 <= bx < GRID_W and 0 <= by < GRID_H:
                    if (
                        self.hive.grid[bx, by] == 0
                        and not self.terrain.water_map[bx, by]
                        and self.terrain.height_map[bx, by] < 60
                    ):
                        self.hive.grid[bx, by] = 5
                        self.hive.houses.append((bx, by))
                        self.hive.update_flow_field()
                        self.goat_counts.setdefault((bx, by), 0)
                        return (bx, by)
        return None

    def spawn_resources(self):
        for x in range(GRID_W):
            for y in range(GRID_H):
                if self.hive.grid[x, y] != 0:
                    continue
                biome = self.terrain.get_biome(x, y)
                if biome == "STONE":
                    if random.random() < STONE_RESPAWN_RATE_STONE_BIOME:
                        self.hive.grid[x, y] = 3
                        continue
                elif biome == "MOUNTAIN":
                    if random.random() < STONE_RESPAWN_RATE_MOUNTAIN_BIOME:
                        self.hive.grid[x, y] = 3
                        continue
                if biome == "GRASS":
                    roll = random.random()
                    if roll < BERRY_RESPAWN_RATE_GRASS:
                        self.hive.grid[x, y] = 2
                    elif roll < BERRY_RESPAWN_RATE_GRASS + WOOD_RESPAWN_RATE_GRASS:
                        self.hive.grid[x, y] = 1
                if biome == "MOUNTAIN" and random.random() < GOAT_SPAWN_RATE_MOUNTAIN:
                    self.goats.append(Goat(x * GRID_SCALE, y * GRID_SCALE))

    def update_logic(self):
        dt = 1.0 / FPS
        self.day_timer += dt

        if self.day_timer > DAY_LENGTH_SEC:
            self.is_night = True

        if self.day_timer > FULL_DAY_LEN:
            self.is_night, self.day_timer = False, 0
            self.spawn_resources()
            domesticated_goats = sum(1 for g in self.goats if g.domesticated and g.alive)
            self.food -= (len(self.agents) * DAILY_FOOD_CONSUMPTION) + (domesticated_goats * GOAT_DAILY_FOOD_CONSUMPTION)
            if self.food <= 0:
                self.food = 0
                if self.agents:
                    random.choice(self.agents).alive = False

        if (self.food >= FOOD_TO_SPAWN and self.stone >= COST_NEW_HOUSE_STONE and self.wood >= COST_NEW_HOUSE_WOOD):
            loc = self.build_house()
            if loc:
                self.food -= FOOD_TO_SPAWN
                self.stone -= COST_NEW_HOUSE_STONE
                self.wood -= COST_NEW_HOUSE_WOOD
                self.spawn_agent(loc)

        for a in self.agents:
            a.update(self.terrain, self.hive, self.agents, self.goats, self.goat_counts,
                     self.food, self.stone, self.wood)
            if a.delivered:
                if a.delivered == "BERRY": self.food += 1
                elif a.delivered == "STONE": self.stone += 1
                elif a.delivered == "WOOD": self.wood += 1
                a.delivered = None
            if a.food_bonus:
                self.food += a.food_bonus
                a.food_bonus = 0

        alive_goats = []
        for g in self.goats:
            g.update(self.terrain, dt)
            if not g.alive:
                if g.domesticated and g.assigned_house is not None:
                    if g.assigned_house in self.goat_counts:
                        self.goat_counts[g.assigned_house] = max(0, self.goat_counts[g.assigned_house] - 1)
            else:
                alive_goats.append(g)
        self.goats = alive_goats
        self.agents = [a for a in self.agents if a.alive]

    def draw(self):
        self.screen.fill((0, 0, 0))
        for x in range(GRID_W):
            for y in range(GRID_H):
                rect = (x * GRID_SCALE, y * GRID_SCALE, GRID_SCALE, GRID_SCALE)
                if self.terrain.water_map[x, y]:
                    col = COLOR_WATER
                else:
                    h = self.terrain.height_map[x, y]
                    col = COLOR_SAND if h < 40 else COLOR_GRASS if h < 60 else COLOR_SNOW
                if self.is_night:
                    col = (col[0] // 3, col[1] // 3, col[2] // 3)
                pygame.draw.rect(self.screen, col, rect)

                rid = self.hive.grid[x, y]
                if rid == 1:
                    pygame.draw.circle(self.screen, COLOR_TREE, (rect[0] + 5, rect[1] + 5), 4)
                elif rid == 2:
                    pygame.draw.circle(self.screen, COLOR_BERRY, (rect[0] + 5, rect[1] + 5), 3)
                elif rid == 3:
                    pygame.draw.circle(self.screen, COLOR_STONE, (rect[0] + 5, rect[1] + 5), 3)
                elif rid == 5:
                    pygame.draw.rect(self.screen, COLOR_HOUSE, rect)
                elif rid == 6:
                    pygame.draw.rect(self.screen, COLOR_VILLAGE_CENTER, rect)

        for g in self.goats:
            pygame.draw.rect(
                self.screen,
                COLOR_GOAT_TAME if g.domesticated else COLOR_GOAT_WILD,
                (g.pos[0] - 3, g.pos[1] - 3, 6, 6),
            )

        for a in self.agents:
            c = (
                (255, 100, 100) if a.carrying == "BERRY" else
                (100, 100, 100) if a.carrying == "STONE" else
                COLOR_WOOD if a.carrying == "WOOD" else a.color
            )
            pygame.draw.circle(self.screen, c, (int(a.pos[0]), int(a.pos[1])), AGENT_RADIUS)

        domesticated_goats = sum(1 for g in self.goats if g.domesticated and g.alive)
        cap_total = len(self.hive.houses) * GOATS_PER_HOUSE
        ui = (
            f"Pop: {len(self.agents)} | Goats: {domesticated_goats}/{cap_total} | "
            f"Food: {int(self.food)} | Stone: {self.stone} | Wood: {self.wood}"
        )
        req = f"Next house: {FOOD_TO_SPAWN}F, {COST_NEW_HOUSE_STONE}S, {COST_NEW_HOUSE_WOOD}W"
        hint = f"[1/2/3] Speed  [SPACE] Pause  [R] Rescan Kinect  —  {self.kinect_status}"

        self.screen.blit(self.font.render(ui, True, (255, 255, 255)), (10, 10))
        self.screen.blit(self.small_font.render(req, True, (200, 200, 200)), (10, 30))
        self.screen.blit(self.small_font.render(hint, True, (180, 220, 255)), (10, 48))

        # --- Depth debug overlay (bottom-right corner) ---
        if DEBUG_SHOW_DEPTH and self._depth_surface is not None:
            ds = self._depth_surface
            pad = 8
            x = WIDTH  - ds.get_width()  - pad
            y = HEIGHT - ds.get_height() - pad
            # Semi-transparent black backing rect
            backing = pygame.Surface((ds.get_width() + 4, ds.get_height() + 4), pygame.SRCALPHA)
            backing.fill((0, 0, 0, 160))
            self.screen.blit(backing, (x - 2, y - 2))
            self.screen.blit(ds, (x, y))
            label = self.small_font.render("Kinect depth", True, (220, 220, 220))
            self.screen.blit(label, (x, y - 16))

        pygame.display.flip()

    def _live_kinect_poll(self):
        """
        Called every KINECT_UPDATE_EVERY_N_FRAMES frames.
        Updates terrain.height_map and (if DEBUG_SHOW_DEPTH) caches a pygame
        surface for the in-sim depth overlay. No water/resource rebuild.
        """
        raw = poll_kinect_raw()
        if raw is not None:
            self.terrain.height_map = depth_to_height_map(raw, GRID_W, GRID_H)
            if DEBUG_SHOW_DEPTH:
                self._depth_surface = depth_to_debug_surface(raw)

    def run(self):
        while True:
            self.clock.tick(FPS)
            self._frame_counter += 1

            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_1:     self.sim_speed = 1
                    if e.key == pygame.K_2:     self.sim_speed = 5
                    if e.key == pygame.K_3:     self.sim_speed = 20
                    if e.key == pygame.K_SPACE: self.paused = not self.paused
                    if e.key == pygame.K_r:     self.rescan_kinect()

            # Live height-map update (cheap — no water/resource rebuild)
            if KINECT_LIVE_UPDATE and self._frame_counter % KINECT_UPDATE_EVERY_N_FRAMES == 0:
                self._live_kinect_poll()

            if not self.paused:
                for _ in range(self.sim_speed):
                    self.update_logic()
            self.draw()


if __name__ == "__main__":
    Simulation().run()