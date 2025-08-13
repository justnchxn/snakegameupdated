
import pygame
import torch
import random
import numpy as np
from collections import deque

from environment import SnakeGameOne, SnakeGameTwo, Direction, Point
from model import Linear_QNet, QTrainer
from ui import make_surface, make_surface_two

DEFAULT_EPSILON = 100
DEFAULT_GAMMA = 0.9
DEFAULT_LR = 0.001

MAX_MEMORY = 100_000
BATCH_SIZE = 1000

class Agent:
    def __init__(self, epsilon=DEFAULT_EPSILON, gamma=DEFAULT_GAMMA, lr=DEFAULT_LR):
        self.num_games = 0
        self.epsilon = epsilon
        self.gamma = gamma
        self.lr = lr
        self.record = 0

        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = Linear_QNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=self.lr, gamma=self.gamma)

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))

    def train_long_memory(self):
        batch = random.sample(self.memory, BATCH_SIZE) if len(self.memory) > BATCH_SIZE else self.memory
        states, actions, rewards, next_states, dones = zip(*batch)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, s, a, r, s2, done):
        self.trainer.train_step([s], [a], [r], [s2], [done])

    def get_action(self, state):
        final_move = [0, 0, 0]
        if random.randint(0, 200) < self.epsilon:
            move = random.randint(0, 2)
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            move = torch.argmax(prediction).item()
        final_move[move] = 1
        return final_move

    def get_action2(self, s): return self.get_action(s)
    def train_short_memory2(self, *a, **k): return self.train_short_memory(*a, **k)
    def remember2(self, *a, **k): return self.remember(*a, **k)
    def train_long_memory2(self): return self.train_long_memory()

    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            (dir_r and game.check_collision(point_r)) or
            (dir_l and game.check_collision(point_l)) or
            (dir_u and game.check_collision(point_u)) or
            (dir_d and game.check_collision(point_d)),

            (dir_u and game.check_collision(point_r)) or
            (dir_d and game.check_collision(point_l)) or
            (dir_l and game.check_collision(point_u)) or
            (dir_r and game.check_collision(point_d)),

            (dir_d and game.check_collision(point_r)) or
            (dir_u and game.check_collision(point_l)) or
            (dir_r and game.check_collision(point_u)) or
            (dir_l and game.check_collision(point_d)),

            dir_l, dir_r, dir_u, dir_d,

            game.food.x < head.x,
            game.food.x > head.x,
            game.food.y < head.y,
            game.food.y > head.y
        ]
        return np.array(state, dtype=int)

class TextBox:
    def __init__(self, rect, text, numeric_type="int", font=None):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.active = False
        self.numeric_type = numeric_type 
        self.font = font or pygame.font.SysFont('Arial', 22)
        self.border_inactive = (60, 60, 60)
        self.border_active = (0, 120, 215)
        self.bg = (255, 255, 255)
        self.fg = (0, 0, 0)

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
        elif event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif event.key == pygame.K_RETURN:
                self.active = False
            else:
                ch = event.unicode
                if self.numeric_type == "int":
                    if ch.isdigit():
                        self.text += ch
                else:  
                    if ch.isdigit():
                        self.text += ch
                    elif ch == '.' and '.' not in self.text:
                        self.text += ch

    def value(self, default_float):
        if self.numeric_type == "int":
            try: return int(self.text)
            except: return DEFAULT_EPSILON
        else:
            try: return float(self.text)
            except: return default_float

    def draw(self, surface):
        pygame.draw.rect(surface, self.bg, self.rect)
        pygame.draw.rect(surface, self.border_active if self.active else self.border_inactive, self.rect, 2)
        txt = self.font.render(self.text if self.text else "", True, self.fg)
        surface.blit(txt, (self.rect.x + 8, self.rect.y + (self.rect.height - txt.get_height()) // 2))

def draw_button(surface, rect, text, base, hover, font, mouse_pos):
    r = pygame.Rect(rect)
    color = hover if r.collidepoint(mouse_pos) else base
    pygame.draw.rect(surface, color, r, border_radius=8)
    label = font.render(text, True, (0, 0, 0))
    surface.blit(label, (r.centerx - label.get_width() // 2, r.centery - label.get_height() // 2))
    return r

def show_menu():
    W, H = 800, 600
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Snake Game Training Menu")
    clock = pygame.time.Clock()
    font_title = pygame.font.SysFont('Arial', 36, bold=True)
    font_label = pygame.font.SysFont('Arial', 22)
    btn_font = pygame.font.SysFont('Arial', 24, bold=True)
    BG = (220, 220, 220)

    form_x = W // 2 - 250
    y = 160
    label_w = 200
    box_w, box_h = 200, 40
    gap = 70

    tb_eps = TextBox((form_x + label_w + 20, y, box_w, box_h), str(DEFAULT_EPSILON), "int")
    tb_gamma = TextBox((form_x + label_w + 20, y + gap, box_w, box_h), str(DEFAULT_GAMMA), "float")
    tb_lr = TextBox((form_x + label_w + 20, y + 2*gap, box_w, box_h), str(DEFAULT_LR), "float")

    BLUE, BLUE_H = (150, 200, 255), (130, 180, 240)
    GREEN, GREEN_H = (150, 255, 150), (130, 235, 130)
    btn1 = pygame.Rect(W//2 - 230, y + 3*gap + 60, 200, 60)
    btn2 = pygame.Rect(W//2 + 30,  y + 3*gap + 60, 200, 60)

    mode = None
    while True:
        mouse = pygame.mouse.get_pos()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); raise SystemExit
            tb_eps.handle_event(event); tb_gamma.handle_event(event); tb_lr.handle_event(event)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if btn1.collidepoint(event.pos): mode = 1; break
                if btn2.collidepoint(event.pos): mode = 2; break
        if mode: break

        screen.fill(BG)
        title = font_title.render("Snake Game Training Menu", True, (20, 20, 20))
        screen.blit(title, (W//2 - title.get_width()//2, 60))
        screen.blit(font_label.render("Exploration Rate (ε):", True, (10,10,10)), (form_x, y + 8))
        screen.blit(font_label.render("Discount Factor (γ):", True, (10,10,10)), (form_x, y + gap + 8))
        screen.blit(font_label.render("Learning Rate (LR):", True, (10,10,10)), (form_x, y + 2*gap + 8))
        helper_font = pygame.font.SysFont('Arial', 16)
        screen.blit(helper_font.render("Epsilon decides how much the snakes “experiment”. Range (0–200+)", True, (60, 60, 60)),
                    (form_x, y + box_h + 6))
        screen.blit(helper_font.render("Gamma decides whether the snakes think ahead or live for the moment. Range (0.0–1.0)", True, (60, 60, 60)),
                    (form_x, y + gap + box_h + 6))
        screen.blit(helper_font.render("Learning Rate devides the size of each learning step. Range (0.0001–0.1)", True, (60, 60, 60)),
                    (form_x, y + 2*gap + box_h + 6))

        tb_eps.draw(screen); tb_gamma.draw(screen); tb_lr.draw(screen)
        draw_button(screen, btn1, "One Snake", BLUE, BLUE_H, btn_font, mouse)
        draw_button(screen, btn2, "Two Snakes", GREEN, GREEN_H, btn_font, mouse)
        pygame.display.flip(); clock.tick(60)

    epsilon = tb_eps.value(DEFAULT_EPSILON)
    gamma = tb_gamma.value(DEFAULT_GAMMA)
    lr = tb_lr.value(DEFAULT_LR)
    return epsilon, gamma, lr, mode
def train_one(epsilon, gamma, lr):
    plot_scores, plot_mean_scores = [], []
    total_score = 0; record = 0

    WIDTH, HEIGHT_GAME = 400, 400
    HUD = 70
    TOTAL_H = HEIGHT_GAME + HUD

    combined = pygame.display.set_mode((WIDTH*2, TOTAL_H))
    pygame.display.set_caption('Snake - Single (Split View)')
    left = combined.subsurface(pygame.Rect(0, 0, WIDTH, TOTAL_H))
    right = combined.subsurface(pygame.Rect(WIDTH, 0, WIDTH, TOTAL_H))

    game = SnakeGameOne(width=WIDTH, height_game=HEIGHT_GAME, hud_height=HUD, display_surface=left)
    game.lr, game.gamma, game.epsilon = lr, gamma, epsilon

    agent = Agent(epsilon=epsilon, gamma=gamma, lr=lr)
    clock = pygame.time.Clock()

    while True:
        game.game_cycle = agent.num_games + 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); raise SystemExit

        s = agent.get_state(game)
        a = agent.get_action(s)
        r, done, score = game.step(a)
        s2 = agent.get_state(game)

        agent.train_short_memory(s, a, r, s2, done)
        agent.remember(s, a, r, s2, done)

        pygame.draw.line(combined, (80,80,80), (WIDTH, 0), (WIDTH, TOTAL_H), 2)

        try:
            surf = make_surface(plot_scores, plot_mean_scores, width=WIDTH, height=HEIGHT_GAME)
            offset_y = (TOTAL_H - HEIGHT_GAME) // 2
            right.blit(surf, (0, offset_y))
        except Exception:
            right.fill((10,10,10))

        pygame.display.flip()
        clock.tick(60)

        if done:
            agent.num_games += 1
            agent.train_long_memory()
            if score > record:
                record = score; agent.model.save('model1.pth')
            plot_scores.append(score)
            total_score += score
            plot_mean_scores.append(total_score / agent.num_games)
            print('Game', agent.num_games, 'Score', score, 'Record:', record)
            game.reset()

def train_two(epsilon, gamma, lr):
    plot1, mean1 = [], []
    plot2, mean2 = [], []
    tot1 = tot2 = 0

    WIDTH, HEIGHT_GAME = 400, 400
    HUD = 100
    TOTAL_H = HEIGHT_GAME + HUD

    combined = pygame.display.set_mode((WIDTH*2, TOTAL_H))
    pygame.display.set_caption('Snake - Two Snakes One Board (Split View)')
    left = combined.subsurface(pygame.Rect(0, 0, WIDTH, TOTAL_H))
    right = combined.subsurface(pygame.Rect(WIDTH, 0, WIDTH, TOTAL_H))

    game = SnakeGameTwo(width=WIDTH, height_game=HEIGHT_GAME, hud_height=HUD, display_surface=left)
    game.lr, game.gamma, game.epsilon = lr, gamma, epsilon

    agent1 = Agent(epsilon=epsilon, gamma=gamma, lr=lr)
    agent2 = Agent(epsilon=epsilon, gamma=gamma, lr=lr)
    clock = pygame.time.Clock()

    while True:
        game.game_cycle = max(agent1.num_games, agent2.num_games) + 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); raise SystemExit

        s1 = agent1.get_state(game); a1 = agent1.get_action(s1)
        s2 = agent2.get_state(game); a2 = agent2.get_action2(s2)

        r1, r2, done, sc1, sc2, winner = game.step(a1, a2)

        n1 = agent1.get_state(game); n2 = agent2.get_state(game)

        agent1.train_short_memory(s1, a1, r1, n1, done); agent1.remember(s1, a1, r1, n1, done)
        agent2.train_short_memory2(s2, a2, r2, n2, done); agent2.remember2(s2, a2, r2, n2, done)

        pygame.draw.line(combined, (80,80,80), (WIDTH, 0), (WIDTH, TOTAL_H), 2)

        try:
            surf = make_surface_two(plot1, plot2, mean1, mean2, width=WIDTH, height=HEIGHT_GAME)
            offset_y = (TOTAL_H - HEIGHT_GAME) // 2
            right.blit(surf, (0, offset_y))
        except Exception:
            right.fill((10,10,10))

        pygame.display.flip()
        clock.tick(60)

        if done:
            agent1.num_games += 1; agent2.num_games += 1
            agent1.train_long_memory(); agent2.train_long_memory2()

            if sc1 > agent1.record: agent1.record = sc1; agent1.model.save('model1_two_on_one.pth')
            if sc2 > agent2.record: agent2.record = sc2; agent2.model.save('model2_two_on_one.pth')

            plot1.append(sc1); plot2.append(sc2)
            tot1 += sc1; tot2 += sc2
            mean1.append(tot1 / agent1.num_games)
            mean2.append(tot2 / agent2.num_games)

            print('Game', agent1.num_games, f'Blue {sc1} / Green {sc2}  Records: {agent1.record} / {agent2.record}  Winner:', winner)
            game.reset()

def main():
    pygame.init()
    epsilon, gamma, lr, mode = show_menu()
    if mode == 1:
        train_one(epsilon, gamma, lr)
    elif mode == 2:
        train_two(epsilon, gamma, lr)
    else:
        print("No mode selected.")

if __name__ == '__main__':
    main()
