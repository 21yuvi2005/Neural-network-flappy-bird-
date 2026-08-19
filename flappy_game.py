import pygame
import random

pygame.init()

WIN_WIDTH = 500
WIN_HEIGHT = 800
win = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("Flappy Bird")

clock = pygame.time.Clock()
class Bird:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.velocity = 0
        self.gravity = 0.5
        self.radius = 15

    def flap(self):
        self.velocity = -8

    def move(self):
        self.velocity += self.gravity
        self.y += self.velocity

    def draw(self, win):
        pygame.draw.circle(win, (255, 255, 0), (int(self.x), int(self.y)), self.radius)
class Pipe:
    def __init__(self, x):
        self.x = x
        self.gap = 180
        self.top_height = random.randint(100, 400)
        self.bottom_y = self.top_height + self.gap
        self.width = 60
        self.vel = 4
        self.passed = False

    def move(self):
        self.x -= self.vel

    def draw(self, win):
        pygame.draw.rect(win, (0, 200, 0), (self.x, 0, self.width, self.top_height))
        pygame.draw.rect(win, (0, 200, 0), (self.x, self.bottom_y, self.width, WIN_HEIGHT - self.bottom_y))

    def collide(self, bird):
        if bird.x + bird.radius > self.x and bird.x - bird.radius < self.x + self.width:
            if bird.y - bird.radius < self.top_height or bird.y + bird.radius > self.bottom_y:
                return True
        return False        
def main():
    bird = Bird(100, 350)
    pipes = [Pipe(600)]
    score = 0
    run = True

    font = pygame.font.SysFont("comicsans", 40)

    while run:
        clock.tick(20)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    bird.flap()

        bird.move()

        add_pipe = False
        remove_pipes = []
        for pipe in pipes:
            pipe.move()

            if pipe.collide(bird):
                run = False  # game over

            if pipe.x + pipe.width < 0:
                remove_pipes.append(pipe)

            if not pipe.passed and pipe.x < bird.x:
                pipe.passed = True
                score += 1
                add_pipe = True

        if add_pipe:
            pipes.append(Pipe(600))

        for pipe in remove_pipes:
            pipes.remove(pipe)

        if bird.y + bird.radius > WIN_HEIGHT or bird.y - bird.radius < 0:
            run = False  # hit floor or ceiling

        win.fill((135, 206, 235))
        for pipe in pipes:
            pipe.draw(win)
        bird.draw(win)

        score_text = font.render(f"Score: {score}", True, (255, 255, 255))
        win.blit(score_text, (10, 10))

        pygame.display.update()

    pygame.quit()

main()