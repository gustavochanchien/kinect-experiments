import pygame
import numpy as np
import random
from noise import pnoise2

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

# --- RESOURCE RESPAWN RATES (ADJUST THESE) ---
# These are per-day spawn chances for *empty* tiles of the given biome.
STONE_RESPAWN_RATE_STONE_BIOME = 0.04     # "STONE" biome tiles (h < 40)
STONE_RESPAWN_RATE_MOUNTAIN_BIOME = 0.01  # "MOUNTAIN" biome tiles (h >= 60)

BERRY_RESPAWN_RATE_GRASS = 0.03
WOOD_RESPAWN_RATE_GRASS = 0.01
GOAT_SPAWN_RATE_MOUNTAIN = 0.005


class Terrain:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.height_map = np.zeros((w, h))
        self.water_map = np.zeros((w, h), dtype=bool)
        self.regenerate()

    def regenerate(self):
        scale, seed = 40.0, np.random.randint(0, 100)
        for x in range(self.w):
            for y in range(self.h):
                val = pnoise2(
                    x / scale,
                    y / scale,
                    octaves=6,
                    persistence=0.5,
                    lacunarity=2.0,
                    repeatx=self.w,
                    repeaty=self.h,
                    base=seed,
                )
                self.height_map[x, y] = (val + 1) * 50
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


class Agent:
    """
    hive.grid ids:
      0 empty
      1 wood
      2 berry
      3 stone (finite node)   <-- NOW LIMITED AGAIN
      5 house
      6 village center

    Features:
      - Stone is finite nodes (grid==3). Nodes respawn via spawn_resources() each day (rate is adjustable).
      - Goats eat village food when domesticated.
      - Max 3 goats per house. If no capacity anywhere, goat is slaughtered for +10 food.
      - SCOUT chooses resource based on which stock is lowest relative to build thresholds.
      - If needed resource isn't found locally, does a longer-range scan for that resource.
    """

    def __init__(self, x, y, family_color, home_loc):
        self.pos = np.array([float(x), float(y)])
        self.vel, self.acc = np.random.randn(2), np.zeros(2)
        self.color = family_color
        self.home = np.array([float(home_loc[0]), float(home_loc[1])])  # pixel coords (center of cell)

        self.state = "SCOUT"
        self.carrying = None
        self.target_coord = None      # (tx, ty)
        self.target_kind = None       # "WOOD"|"BERRY"|"STONE"
        self.alive = True
        self.stuck_timer = 0

        # Simulation consumes these after update()
        self.delivered = None  # 'WOOD'/'STONE'/'BERRY'
        self.food_bonus = 0    # e.g. from slaughtering goats

    def _home_grid(self):
        return (int(self.home[0] // GRID_SCALE), int(self.home[1] // GRID_SCALE))

    def _choose_house_for_goat(self, goat, hive, goat_counts):
        preferred = self._home_grid()
        if preferred in goat_counts and goat_counts[preferred] < GOATS_PER_HOUSE:
            return preferred

        best = None
        best_d2 = float("inf")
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

        # Deadlock Break
        if np.linalg.norm(self.vel) < 0.2:
            self.stuck_timer += 1
            if self.stuck_timer > 15:
                angle = random.uniform(0, 2 * np.pi)
                self.pos += np.array([np.cos(angle), np.sin(angle)]) * 15
                self.stuck_timer = 0
        else:
            self.stuck_timer = 0

        # Goat interactions
        for g in goats:
            if g.alive and (not g.domesticated) and np.linalg.norm(self.pos - g.pos) < 20:
                house = self._choose_house_for_goat(g, hive, goat_counts)
                if house is None:
                    g.alive = False
                    self.food_bonus += GOAT_SLAUGHTER_FOOD
                else:
                    g.tame(house)
                    goat_counts[house] = goat_counts.get(house, 0) + 1

        # Physics: repel only if not returning (prevents door clumping)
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

                # Validate target still available (and clear stale claims)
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

        # Integrate
        self.vel += self.acc
        curr_limit = active_max_speed * (0.4 if in_water else 1.0)
        mag = np.linalg.norm(self.vel)
        if mag > curr_limit:
            self.vel = (self.vel / mag) * curr_limit
        self.pos += self.vel
        self.acc *= 0
        self.pos = np.clip(self.pos, 0, [WIDTH, HEIGHT])

    def scan(self, hive, gx, gy, food_stock, stone_stock, wood_stock):
        """
        Pick what to collect based on which resource is lowest relative to build thresholds.
        Then:
          - Try local scan (r=18) for the priority list.
          - If nothing found locally, do long-range scan for MOST needed resource (helps with rim resources).
        Returns (tx, ty, kind) where kind is:
          "WOOD", "BERRY", "STONE"
        """

        # Lowest ratio => most needed
        need_ratio = {
            "FOOD": food_stock / max(FOOD_TO_SPAWN, 1),
            "STONE": stone_stock / max(COST_NEW_HOUSE_STONE, 1),
            "WOOD": wood_stock / max(COST_NEW_HOUSE_WOOD, 1),
        }
        priority = sorted(need_ratio.keys(), key=lambda k: need_ratio[k])
        most_needed = priority[0]

        def find_best(kind, r):
            best = None
            best_d2 = float("inf")

            for x in range(gx - r, gx + r + 1):
                for y in range(gy - r, gy + r + 1):
                    if not (0 <= x < GRID_W and 0 <= y < GRID_H):
                        continue
                    if (x, y) in hive.claims:
                        continue

                    cell = hive.grid[x, y]
                    ok = False

                    if kind == "WOOD":
                        ok = (cell == 1)
                    elif kind == "FOOD":
                        ok = (cell == 2)
                    else:  # "STONE"
                        ok = (cell == 3)

                    if not ok:
                        continue

                    dx = x - gx
                    dy = y - gy
                    d2 = dx * dx + dy * dy
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (x, y)

            return best

        # 1) Normal local scan
        local_r = 18
        for kind in priority:
            spot = find_best(kind, local_r)
            if spot:
                x, y = spot
                if kind == "WOOD":
                    return (x, y, "WOOD")
                if kind == "FOOD":
                    return (x, y, "BERRY")
                return (x, y, "STONE")

        # 2) Long-range scan for the MOST needed resource only
        long_r = 70  # tweak 50–90 depending on how rim-heavy your resources are
        spot = find_best(most_needed, long_r)
        if spot:
            x, y = spot
            if most_needed == "WOOD":
                return (x, y, "WOOD")
            if most_needed == "FOOD":
                return (x, y, "BERRY")
            return (x, y, "STONE")

        return None

    def harvest(self, hive, tx, ty):
        res = hive.grid[tx, ty]
        if res == 1:
            self.carrying = "WOOD"
        elif res == 2:
            self.carrying = "BERRY"
        elif res == 3:
            self.carrying = "STONE"
        else:
            self.carrying = None

        if self.carrying:
            # Deplete node
            hive.grid[tx, ty] = 0
            if (tx, ty) in hive.claims:
                hive.claims.remove((tx, ty))
            self.state, self.target_coord, self.target_kind = "RETURN", None, None
        else:
            if (tx, ty) in hive.claims:
                hive.claims.remove((tx, ty))
            self.state, self.target_coord, self.target_kind = "SCOUT", None, None


class Simulation:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 14, True)
        self.small_font = pygame.font.SysFont("Arial", 12)

        self.terrain, self.hive = Terrain(GRID_W, GRID_H), HiveMind(GRID_W, GRID_H)
        self.agents, self.goats, self.food, self.stone, self.wood = [], [], 15, 0, 0

        self.village_center_grid = (GRID_W // 2, GRID_H // 2)
        self.hive.houses.append(self.village_center_grid)
        self.hive.grid[self.village_center_grid] = 6
        self.hive.update_flow_field()

        # Track goat occupancy per house (grid coords). Village center counts as a "house" for goats.
        self.goat_counts = {tuple(self.village_center_grid): 0}

        self.sim_speed, self.paused, self.day_timer, self.is_night = 1, False, 0, False

        for _ in range(6):
            self.spawn_agent(self.village_center_grid)
        self.spawn_resources()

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

                        # Track goat capacity for this new house
                        self.goat_counts.setdefault((bx, by), 0)
                        return (bx, by)
        return None

    def spawn_resources(self):
        """
        Called at init + once per day.
        Any cell with hive.grid[x,y] == 0 can potentially respawn a node depending on biome + rate.
        Adjust the rates at the top of the file.
        """
        for x in range(GRID_W):
            for y in range(GRID_H):
                if self.hive.grid[x, y] != 0:
                    continue  # only respawn on empty tiles

                biome = self.terrain.get_biome(x, y)

                # Stone respawn (LIMITED nodes)
                if biome == "STONE":
                    if random.random() < STONE_RESPAWN_RATE_STONE_BIOME:
                        self.hive.grid[x, y] = 3
                        continue
                elif biome == "MOUNTAIN":
                    # Optional: allow some stone nodes to respawn on mountains too (still finite nodes)
                    if random.random() < STONE_RESPAWN_RATE_MOUNTAIN_BIOME:
                        self.hive.grid[x, y] = 3
                        continue

                # Grass biome: berries + wood
                if biome == "GRASS":
                    roll = random.random()
                    if roll < BERRY_RESPAWN_RATE_GRASS:
                        self.hive.grid[x, y] = 2
                    elif roll < BERRY_RESPAWN_RATE_GRASS + WOOD_RESPAWN_RATE_GRASS:
                        self.hive.grid[x, y] = 1

                # Mountain biome: goats (separate from stone respawn)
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

        # Build + spawn new agent only when resource thresholds are met
        if (
            self.food >= FOOD_TO_SPAWN
            and self.stone >= COST_NEW_HOUSE_STONE
            and self.wood >= COST_NEW_HOUSE_WOOD
        ):
            loc = self.build_house()
            if loc:
                self.food -= FOOD_TO_SPAWN
                self.stone -= COST_NEW_HOUSE_STONE
                self.wood -= COST_NEW_HOUSE_WOOD
                self.spawn_agent(loc)

        # Update agents first, then consume deliveries / bonuses
        for a in self.agents:
            a.update(
                self.terrain,
                self.hive,
                self.agents,
                self.goats,
                self.goat_counts,
                self.food,
                self.stone,
                self.wood,
            )

            if a.delivered:
                if a.delivered == "BERRY":
                    self.food += 1
                elif a.delivered == "STONE":
                    self.stone += 1
                elif a.delivered == "WOOD":
                    self.wood += 1
                a.delivered = None

            if a.food_bonus:
                self.food += a.food_bonus
                a.food_bonus = 0

        # Update goats; if domesticated goat dies, free a slot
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
                (255, 100, 100)
                if a.carrying == "BERRY"
                else (100, 100, 100)
                if a.carrying == "STONE"
                else COLOR_WOOD
                if a.carrying == "WOOD"
                else a.color
            )
            pygame.draw.circle(self.screen, c, (int(a.pos[0]), int(a.pos[1])), AGENT_RADIUS)

        domesticated_goats = sum(1 for g in self.goats if g.domesticated and g.alive)
        cap_total = len(self.hive.houses) * GOATS_PER_HOUSE
        ui = (
            f"Pop: {len(self.agents)} | Goats: {domesticated_goats}/{cap_total} | "
            f"Food: {int(self.food)} | Stone: {self.stone} | Wood: {self.wood}"
        )
        req = f"Next: {FOOD_TO_SPAWN}F, {COST_NEW_HOUSE_STONE}S, {COST_NEW_HOUSE_WOOD}W"
        rates = f"Stone respawn: stone={STONE_RESPAWN_RATE_STONE_BIOME}, mtn={STONE_RESPAWN_RATE_MOUNTAIN_BIOME}"
        self.screen.blit(self.font.render(ui, True, (255, 255, 255)), (10, 10))
        self.screen.blit(self.small_font.render(req, True, (200, 200, 200)), (10, 30))
        self.screen.blit(self.small_font.render(rates, True, (200, 200, 200)), (10, 48))
        pygame.display.flip()

    def run(self):
        while True:
            self.clock.tick(FPS)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit()
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_1:
                        self.sim_speed = 1
                    if e.key == pygame.K_2:
                        self.sim_speed = 5
                    if e.key == pygame.K_3:
                        self.sim_speed = 20
                    if e.key == pygame.K_SPACE:
                        self.paused = not self.paused

            if not self.paused:
                for _ in range(self.sim_speed):
                    self.update_logic()
            self.draw()


if __name__ == "__main__":
    Simulation().run()
