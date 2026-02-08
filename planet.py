import pygame
import math
import csv

# =============================
# CONFIG
# =============================
WIDTH, HEIGHT = 1500, 800
FPS = 60

G = 0.5
DT = 0.2
SOFTENING = 2

EULER = "Euler"
RK4 = "RK4"
SYMPLECTIC = "Symplectic"

BG = (10, 10, 20)
WHITE = (220, 220, 220)
RED = (255, 100, 100)
GREEN = (100, 255, 100)
BLUE = (120, 170, 255)
YELLOW = (255, 200, 50)
GRAY = (200, 200, 200)

# =============================
# BODY
# =============================
class Body:
    def __init__(self, pos, vel, mass, color):
        self.pos = pygame.Vector2(pos)
        self.vel = pygame.Vector2(vel)
        self.mass = mass
        self.radius = max(3, int(mass ** (1 / 3)))
        self.color = color
        self.trail = []

# =============================
# ORBIT HELPER
# =============================
def create_circular_orbit(primary, secondary):
    r_vec = secondary.pos - primary.pos
    r = r_vec.length()
    if r == 0:
        return
    v = math.sqrt(G * primary.mass / r)
    tangent = pygame.Vector2(-r_vec.y, r_vec.x).normalize()
    secondary.vel = tangent * v

# =============================
# PHYSICS ENGINE
# =============================
class PhysicsEngine:
    def __init__(self, bodies, integrator):
        self.bodies = bodies
        self.integrator = integrator

    def accelerations(self, positions):
        acc = [pygame.Vector2(0, 0) for _ in self.bodies]
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                r = positions[j] - positions[i]
                d = r.length() + SOFTENING
                f = G * self.bodies[i].mass * self.bodies[j].mass / (d ** 2)
                dir = r.normalize()
                acc[i] += dir * f / self.bodies[i].mass
                acc[j] -= dir * f / self.bodies[j].mass
        return acc

    def step(self):
        if self.integrator == EULER:
            self.step_euler()
        elif self.integrator == RK4:
            self.step_rk4()
        else:
            self.step_symplectic()
        self.handle_collisions()

    def step_euler(self):
        acc = self.accelerations([b.pos for b in self.bodies])
        for b, a in zip(self.bodies, acc):
            b.vel += a * DT
            b.pos += b.vel * DT
            self._trail(b)

    def step_rk4(self):
        p0 = [b.pos for b in self.bodies]
        v0 = [b.vel for b in self.bodies]

        a1 = self.accelerations(p0)
        p2 = [p + v * DT / 2 for p, v in zip(p0, v0)]
        v2 = [v + a * DT / 2 for v, a in zip(v0, a1)]
        a2 = self.accelerations(p2)

        p3 = [p + v * DT / 2 for p, v in zip(p0, v2)]
        v3 = [v + a * DT / 2 for v, a in zip(v0, a2)]
        a3 = self.accelerations(p3)

        p4 = [p + v * DT for p, v in zip(p0, v3)]
        v4 = [v + a * DT for v, a in zip(v0, a3)]
        a4 = self.accelerations(p4)

        for i, b in enumerate(self.bodies):
            b.pos += (DT / 6) * (v0[i] + 2*v2[i] + 2*v3[i] + v4[i])
            b.vel += (DT / 6) * (a1[i] + 2*a2[i] + 2*a3[i] + a4[i])
            self._trail(b)

    def step_symplectic(self):
        acc = self.accelerations([b.pos for b in self.bodies])
        for b, a in zip(self.bodies, acc):
            b.vel += 0.5 * a * DT
            b.pos += b.vel * DT

        acc2 = self.accelerations([b.pos for b in self.bodies])
        for b, a in zip(self.bodies, acc2):
            b.vel += 0.5 * a * DT
            self._trail(b)

    def handle_collisions(self):
        merged = set()
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                b1, b2 = self.bodies[i], self.bodies[j]
                if b1 in merged or b2 in merged:
                    continue
                if b1.pos.distance_to(b2.pos) <= b1.radius + b2.radius:
                    m = b1.mass + b2.mass
                    pos = (b1.pos*b1.mass + b2.pos*b2.mass) / m
                    vel = (b1.vel*b1.mass + b2.vel*b2.mass) / m
                    merged.add(b1)
                    merged.add(b2)
                    self.bodies.append(
                        Body(pos, vel, m, b1.color if b1.mass > b2.mass else b2.color)
                    )
        if merged:
            self.bodies[:] = [b for b in self.bodies if b not in merged]

    def energy(self):
        ke = sum(0.5 * b.mass * b.vel.length_squared() for b in self.bodies)
        pe = 0
        for i in range(len(self.bodies)):
            for j in range(i + 1, len(self.bodies)):
                d = (self.bodies[j].pos - self.bodies[i].pos).length() + SOFTENING
                pe -= G * self.bodies[i].mass * self.bodies[j].mass / d
        return ke + pe

    def _trail(self, b):
        b.trail.append(b.pos.copy())
        if len(b.trail) > 300:
            b.trail.pop(0)

# =============================
# WORLD
# =============================
class World:
    def __init__(self, bodies, integrator):
        self.bodies = bodies
        self.engine = PhysicsEngine(self.bodies, integrator)
        self.energy_log = []

    def step(self):
        self.engine.step()
        self.energy_log.append(self.engine.energy())
        if len(self.energy_log) > 400:
            self.energy_log.pop(0)

# =============================
# UTILS
# =============================
def energy_slope(hist):
    if len(hist) < 2:
        return 0.0
    return (hist[-1] - hist[0]) / (len(hist) * DT)

def draw_graph(screen, data, x, y, w, h, color):
    if len(data) < 2:
        return
    mn, mx = min(data), max(data)
    span = max(mx - mn, 1e-6)
    pts = []
    for i, e in enumerate(data):
        px = x + i / len(data) * w
        py = y + h - (e - mn) / span * h
        pts.append((px, py))
    pygame.draw.lines(screen, color, False, pts, 2)

# =============================
# MAIN
# =============================
def main():
    global DT
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("N-Body Physics Lab (No Rockets)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 18)

    def seed():
        sun = Body((WIDTH//6, HEIGHT//2), (0, 0), 100000, YELLOW)
        planet = Body((WIDTH//6 + 220, HEIGHT//2), (0, 0), 10, BLUE)
        create_circular_orbit(sun, planet)

        angle = math.radians(60)
        r = (planet.pos - sun.pos).length()
        l4 = Body(
            pos=sun.pos + pygame.Vector2(r*math.cos(angle), r*math.sin(angle)),
            vel=planet.vel,
            mass=0.05,
            color=GRAY
        )
        return [sun, planet, l4]

    worlds = [
        World(seed(), EULER),
        World(seed(), RK4),
        World(seed(), SYMPLECTIC)
    ]

    csv_file = open("energy_log.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "time", "energy_euler", "energy_rk4", "energy_symplectic", "DT", "num_bodies"
    ])
    sim_time = 0.0

    adding = False
    temp_pos = None
    temp_vel = pygame.Vector2()
    temp_mass = 20

    running = True
    while running:
        clock.tick(FPS)
        screen.fill(BG)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_n:
                    adding = True
                    temp_pos = None

                if adding:
                    if event.key == pygame.K_UP:
                        temp_mass += 5
                    if event.key == pygame.K_DOWN:
                        temp_mass = max(5, temp_mass - 5)
                    if event.key == pygame.K_RETURN and temp_pos:
                        for w in worlds:
                            w.bodies.append(
                                Body(temp_pos, temp_vel, temp_mass, BLUE)
                            )
                        adding = False
                    if event.key == pygame.K_ESCAPE:
                        adding = False

                if event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    DT *= 1.2
                if event.key == pygame.K_MINUS:
                    DT = max(0.01, DT / 1.2)

            if adding:
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    temp_pos = pygame.Vector2(event.pos)
                if event.type == pygame.MOUSEMOTION and temp_pos:
                    temp_vel = (pygame.Vector2(event.pos) - temp_pos) * 0.05

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                for w in worlds:
                    for b in reversed(w.bodies):
                        if b.pos.distance_to(event.pos) < b.radius:
                            w.bodies.remove(b)
                            break

        for w in worlds:
            w.bodies[0].vel = pygame.Vector2(0, 0)
            w.step()

        energies = [w.engine.energy() for w in worlds]
        csv_writer.writerow([
            sim_time, energies[0], energies[1], energies[2], DT, len(worlds[0].bodies)
        ])
        sim_time += DT

        for i, w in enumerate(worlds):
            offset = i * WIDTH // 3
            for b in w.bodies:
                trail = [(p.x + offset, p.y) for p in b.trail]
                if len(trail) > 2:
                    pygame.draw.lines(screen, b.color, False, trail, 1)
                pygame.draw.circle(
                    screen, b.color,
                    (int(b.pos.x + offset), int(b.pos.y)),
                    b.radius
                )

            draw_graph(
                screen, w.energy_log,
                offset + 20, HEIGHT - 160,
                WIDTH//3 - 40, 120,
                [RED, GREEN, BLUE][i]
            )

            label = f"{w.engine.integrator} slope: {energy_slope(w.energy_log):.4f}"
            screen.blit(font.render(label, True, WHITE), (offset + 10, 10))

        if adding and temp_pos:
            pygame.draw.line(screen, RED, temp_pos, pygame.mouse.get_pos(), 2)
            pygame.draw.circle(
                screen, BLUE, temp_pos,
                max(3, int(temp_mass ** (1/3)))
            )

        ui = [
            "N add body | drag = velocity | ↑↓ mass | ENTER confirm",
            "Right click delete | + / - DT",
            f"DT = {DT:.3f}"
        ]
        for i, t in enumerate(ui):
            screen.blit(font.render(t, True, WHITE), (10, HEIGHT - 25 - i*18))

        pygame.display.flip()

    csv_file.close()
    pygame.quit()

if __name__ == "__main__":
    main()
