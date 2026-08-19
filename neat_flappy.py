import pygame
import random
import math
import neat
import os
import pickle
import matplotlib.pyplot as plt

pygame.init()

GAME_WIDTH = 500
NET_WIDTH = 400
WIN_HEIGHT = 800
GROUND_HEIGHT = 40

win = pygame.display.set_mode((GAME_WIDTH + NET_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Flappy Bird AI")

game_surface = pygame.Surface((GAME_WIDTH, WIN_HEIGHT))
net_surface = pygame.Surface((NET_WIDTH, WIN_HEIGHT))

clock = pygame.time.Clock()
font = pygame.font.SysFont("comicsans", 30)
small_font = pygame.font.SysFont("comicsans", 16)

SKY_TOP = (100, 180, 235)
SKY_BOTTOM = (200, 230, 250)
sky_surface = pygame.Surface((GAME_WIDTH, WIN_HEIGHT))
for row in range(WIN_HEIGHT):
    t = row / WIN_HEIGHT
    r = int(SKY_TOP[0] + (SKY_BOTTOM[0] - SKY_TOP[0]) * t)
    g = int(SKY_TOP[1] + (SKY_BOTTOM[1] - SKY_TOP[1]) * t)
    b = int(SKY_TOP[2] + (SKY_BOTTOM[2] - SKY_TOP[2]) * t)
    pygame.draw.line(sky_surface, (r, g, b), (0, row), (GAME_WIDTH, row))

CLOUDS = [(60, 90, 40), (220, 150, 30), (350, 60, 35), (150, 220, 25)]


def draw_clouds(surface, offset):
    for cx, cy, r in CLOUDS:
        x = (cx - offset) % (GAME_WIDTH + 100) - 50
        pygame.draw.ellipse(surface, (255, 255, 255), (x - r, cy - r // 2, r * 2, r))
        pygame.draw.ellipse(surface, (255, 255, 255), (x - r // 2, cy - r, r * int(1.4), r))


def draw_ground(surface, offset):
    ground_y = WIN_HEIGHT - GROUND_HEIGHT
    pygame.draw.rect(surface, (222, 184, 135), (0, ground_y, GAME_WIDTH, GROUND_HEIGHT))
    pygame.draw.rect(surface, (139, 105, 20), (0, ground_y, GAME_WIDTH, 6))
    stripe_gap = 20
    start = -int(offset) % stripe_gap
    for x in range(start, GAME_WIDTH, stripe_gap):
        pygame.draw.line(surface, (190, 150, 100), (x, ground_y + 6), (x - 8, WIN_HEIGHT), 2)


class Bird:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.velocity = 0
        self.gravity = 0.5
        self.radius = 15
        self.flap_timer = 0

    def flap(self):
        self.velocity = -8
        self.flap_timer = 8

    def move(self):
        self.velocity += self.gravity
        self.y += self.velocity
        if self.flap_timer > 0:
            self.flap_timer -= 1

    def draw(self, surface):
        angle = max(-25, min(70, self.velocity * 4))
        body_color = (255, 205, 40)

        wing_up = self.flap_timer > 4
        wing_offset = -8 if wing_up else 6

        rad = math.radians(angle)
        cx, cy = self.x, self.y

        def rot(px, py):
            dx, dy = px - cx, py - cy
            rx = dx * math.cos(rad) - dy * math.sin(rad)
            ry = dx * math.sin(rad) + dy * math.cos(rad)
            return (cx + rx, cy + ry)

        body_rect = pygame.Rect(0, 0, self.radius * 2 + 6, self.radius * 2)
        body_rect.center = (int(cx), int(cy))
        pygame.draw.ellipse(surface, body_color, body_rect)
        pygame.draw.ellipse(surface, (200, 150, 20), body_rect, 2)

        wing_points = [rot(cx - 4, cy), rot(cx - 16, cy + wing_offset), rot(cx - 2, cy + 10)]
        pygame.draw.polygon(surface, (230, 170, 20), wing_points)

        eye_pos = rot(cx + 8, cy - 5)
        pygame.draw.circle(surface, (255, 255, 255), (int(eye_pos[0]), int(eye_pos[1])), 4)
        pygame.draw.circle(surface, (30, 30, 30), (int(eye_pos[0]) + 1, int(eye_pos[1])), 2)

        beak_points = [rot(cx + self.radius, cy - 2), rot(cx + self.radius + 10, cy + 2),
                       rot(cx + self.radius, cy + 6)]
        pygame.draw.polygon(surface, (255, 130, 20), beak_points)


class Pipe:
    def __init__(self, x):
        self.x = x
        self.gap = 130
        self.top_height = random.randint(50, 500)
        self.bottom_y = self.top_height + self.gap
        self.width = 60
        self.vel = 6
        self.passed = False

    def move(self):
        self.x -= self.vel

    def draw(self, surface):
        body_color = (60, 170, 70)
        shade_color = (40, 130, 50)
        cap_color = (80, 200, 95)

        pygame.draw.rect(surface, body_color, (self.x, 0, self.width, self.top_height))
        pygame.draw.rect(surface, shade_color, (self.x + self.width - 12, 0, 12, self.top_height))
        pygame.draw.rect(surface, cap_color, (self.x - 4, self.top_height - 24, self.width + 8, 24))

        bottom_h = WIN_HEIGHT - self.bottom_y
        pygame.draw.rect(surface, body_color, (self.x, self.bottom_y, self.width, bottom_h))
        pygame.draw.rect(surface, shade_color, (self.x + self.width - 12, self.bottom_y, 12, bottom_h))
        pygame.draw.rect(surface, cap_color, (self.x - 4, self.bottom_y, self.width + 8, 24))

    def collide(self, bird):
        if bird.x + bird.radius > self.x and bird.x - bird.radius < self.x + self.width:
            if bird.y - bird.radius < self.top_height or bird.y + bird.radius > self.bottom_y:
                return True
        return False


def get_node_activations(net, inputs):
    values = {}
    for k, v in zip(net.input_nodes, inputs):
        values[k] = v
    for node, act_func, agg_func, bias, response, links in net.node_evals:
        node_inputs = [values[i] * w for i, w in links if i in values]
        s = agg_func(node_inputs) if node_inputs else 0.0
        values[node] = act_func(bias + response * s)
    return values


def draw_network(surface, net, activations):
    input_keys = net.input_nodes
    output_keys = net.output_nodes
    hidden_keys = [n for n, *_ in net.node_evals if n not in output_keys]

    input_labels = ["Bird Y", "Top Dist", "Bottom Dist"]
    labels = {}
    for i, k in enumerate(input_keys):
        labels[k] = input_labels[i] if i < len(input_labels) else f"In{i}"
    for i, k in enumerate(hidden_keys):
        labels[k] = f"H{i + 1}"
    for k in output_keys:
        labels[k] = "Flap"

    positions = {}
    for i, k in enumerate(input_keys):
        y = (i + 1) * WIN_HEIGHT // (len(input_keys) + 1)
        positions[k] = (60, y)
    for i, k in enumerate(hidden_keys):
        y = (i + 1) * WIN_HEIGHT // (len(hidden_keys) + 1) if hidden_keys else WIN_HEIGHT // 2
        positions[k] = (NET_WIDTH // 2, y)
    for i, k in enumerate(output_keys):
        y = (i + 1) * WIN_HEIGHT // (len(output_keys) + 1)
        positions[k] = (NET_WIDTH - 70, y)

    for row in range(WIN_HEIGHT):
        t = row / WIN_HEIGHT
        shade = int(18 + 20 * t)
        pygame.draw.line(surface, (shade, shade, shade + 12), (0, row), (NET_WIDTH, row))

    for node, act_func, agg_func, bias, response, links in net.node_evals:
        for src, weight in links:
            if src not in positions or node not in positions:
                continue
            x1, y1 = positions[src]
            x2, y2 = positions[node]

            src_val = activations.get(src, 0)
            strength = abs(src_val * weight)
            firing = strength > 0.3

            base_color = (40, 220, 90) if weight >= 0 else (220, 60, 60)

            if firing:
                color = base_color
                line_width = 3
                glow_color = tuple(min(255, c + 60) for c in base_color)
                pygame.draw.line(surface, glow_color, (x1, y1), (x2, y2), line_width + 3)
            else:
                color = tuple(c // 4 for c in base_color)
                line_width = 1

            pygame.draw.line(surface, color, (x1, y1), (x2, y2), line_width)

    for k, (x, y) in positions.items():
        val = activations.get(k, 0)
        intensity = min(255, int(abs(val) * 255))
        fill = (intensity, 255, intensity) if val >= 0 else (255, intensity, intensity)

        if abs(val) > 0.3:
            pygame.draw.circle(surface, tuple(min(255, c + 40) for c in fill), (x, y), 30)
        pygame.draw.circle(surface, fill, (x, y), 22)
        pygame.draw.circle(surface, (255, 255, 255), (x, y), 22, 2)

        label = labels.get(k, str(k))
        text = small_font.render(label, True, (255, 255, 255))
        surface.blit(text, (x - text.get_width() // 2, y + 26))

    title = small_font.render("Live Network — Current Best Bird", True, (255, 255, 255))
    surface.blit(title, (10, 10))

    legend_y = WIN_HEIGHT - 60
    pygame.draw.line(surface, (40, 220, 90), (20, legend_y), (50, legend_y), 3)
    surface.blit(small_font.render("Positive weight", True, (255, 255, 255)), (58, legend_y - 8))
    pygame.draw.line(surface, (220, 60, 60), (20, legend_y + 20), (50, legend_y + 20), 3)
    surface.blit(small_font.render("Negative weight", True, (255, 255, 255)), (58, legend_y + 12))


def eval_genomes(genomes, config):
    birds = []
    nets = []
    ge = []

    for genome_id, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        nets.append(net)
        birds.append(Bird(100, 350))
        genome.fitness = 0
        ge.append(genome)

    pipes = [Pipe(600)]
    score = 0
    run = True
    scroll_offset = 0

    while run and len(birds) > 0:
        clock.tick(0)
        scroll_offset += 2

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        pipe_ind = 0
        if len(pipes) > 1 and birds[0].x > pipes[0].x + pipes[0].width:
            pipe_ind = 1

        for x, bird in enumerate(birds):
            ge[x].fitness += 0.1
            bird.move()

            output = nets[x].activate((
                bird.y,
                abs(bird.y - pipes[pipe_ind].top_height),
                abs(bird.y - pipes[pipe_ind].bottom_y)
            ))

            if output[0] > 0.5:
                bird.flap()

        add_pipe = False
        remove_pipes = []
        for pipe in pipes:
            pipe.move()

            for x, bird in enumerate(birds):
                if pipe.collide(bird):
                    ge[x].fitness -= 1
                    nets.pop(x)
                    ge.pop(x)
                    birds.pop(x)

            if pipe.x + pipe.width < 0:
                remove_pipes.append(pipe)

            if not pipe.passed and pipe.x < (birds[0].x if birds else 0):
                pipe.passed = True
                score += 1
                add_pipe = True

        if add_pipe:
            for genome in ge:
                genome.fitness += 5
            pipes.append(Pipe(600))

        for pipe in remove_pipes:
            pipes.remove(pipe)

        for x, bird in enumerate(birds):
            if bird.y + bird.radius > WIN_HEIGHT - GROUND_HEIGHT or bird.y - bird.radius < 0:
                nets.pop(x)
                ge.pop(x)
                birds.pop(x)

        game_surface.blit(sky_surface, (0, 0))
        draw_clouds(game_surface, scroll_offset * 0.3)
        for pipe in pipes:
            pipe.draw(game_surface)
        draw_ground(game_surface, scroll_offset)
        for bird in birds:
            bird.draw(game_surface)

        score_text = font.render(f"Score: {score}", True, (255, 255, 255))
        game_surface.blit(score_text, (10, 10))
        alive_text = font.render(f"Alive: {len(birds)}", True, (255, 255, 255))
        game_surface.blit(alive_text, (10, 50))

        if birds:
            best_idx = max(range(len(birds)), key=lambda i: ge[i].fitness)
            pi = 0
            if len(pipes) > 1 and birds[best_idx].x > pipes[0].x + pipes[0].width:
                pi = 1
            inputs = (
                birds[best_idx].y,
                abs(birds[best_idx].y - pipes[pi].top_height),
                abs(birds[best_idx].y - pipes[pi].bottom_y)
            )
            activations = get_node_activations(nets[best_idx], inputs)
            draw_network(net_surface, nets[best_idx], activations)
        else:
            net_surface.fill((18, 18, 28))

        win.blit(game_surface, (0, 0))
        win.blit(net_surface, (GAME_WIDTH, 0))
        pygame.display.update()

        if score > 50:
            break


def run(config_path):
    config = neat.config.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    winner = population.run(eval_genomes, 50)

    print("\nBest genome:\n", winner)

    with open("best_bird.pkl", "wb") as f:
        pickle.dump(winner, f)

    generations = list(range(len(stats.most_fit_genomes)))
    best_fitness = [genome.fitness for genome in stats.most_fit_genomes]
    avg_fitness = stats.get_fitness_mean()

    peak_gen = best_fitness.index(max(best_fitness))
    peak_val = max(best_fitness)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(11, 6.5))

    ax.plot(generations, best_fitness, label="Best Fitness", color="#2e7d32", linewidth=2.5)
    ax.plot(generations, avg_fitness, label="Average Fitness", color="#1565c0",
             linestyle="--", linewidth=1.8)
    ax.fill_between(generations, avg_fitness, best_fitness, color="#a5d6a7", alpha=0.25)

    ax.scatter([peak_gen], [peak_val], color="#2e7d32", s=70, zorder=5)
    ax.annotate(f"Peak: {peak_val:.0f}", xy=(peak_gen, peak_val),
                xytext=(-8, 12), textcoords="offset points",
                fontsize=10, fontweight="bold", color="#2e7d32", ha="right")

    ax.margins(x=0.08, y=0.1)
    ax.set_xlabel("Generation", fontsize=12)
    ax.set_ylabel("Fitness", fontsize=12)
    ax.set_title("Flappy Bird AI — Learning Progress Over Generations",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, loc="upper left")

    plt.tight_layout()
    plt.savefig("learning_progress.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, "config-feedforward.txt")
    run(config_path)