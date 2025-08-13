import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

pygame.init()
font = pygame.font.SysFont('Arial', 10, bold=True)

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREY = (40, 40, 40)

OUTER_BLUE = (70, 130, 180)
INNER_BLUE = (120, 180, 255)
OUTER_GREEN = (60, 160, 80)
INNER_GREEN = (140, 220, 140)

INNER_RED = (255, 80, 80)
OUTER_RED = (200, 40, 40)

BLOCK_SIZE = 20
SPEED = 200

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

Point = namedtuple('Point', 'x y')


class SnakeGameOne:
    def __init__(self, width=400, height_game=400, hud_height=70, display_surface=None):
        self.lr = 0.001
        self.epsilon = 100
        self.gamma = 0.9
        self.width = width
        self.game_height = height_game
        self.hud_height = hud_height
        self.height = height_game + hud_height

        if display_surface is None:
            self.display = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption('Snake')
            self.managed = False
        else:
            self.display = display_surface
            self.managed = True

        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2, self.game_height // 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]
        self.score = 0
        self.food = None
        self.place_food()
        self.frame_iteration = 0
        self.last_reward = 0

    def place_food(self):
        self.food = Point(
            random.randint(0, (self.width - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE,
            random.randint(0, (self.game_height - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE,
        )
        if self.food in self.snake:
            self.place_food()

    def step(self, action):
        self.frame_iteration += 1

    
        self.move(action)
        self.snake.insert(0, self.head)

        reward = 0
        game_over = False


        if self.check_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            self.last_reward = reward
            return reward, game_over, self.score


        if self.head == self.food:
            self.score += 1
            reward = 10
            self.place_food()
        else:
            self.snake.pop()

        self.update()
        self.clock.tick(SPEED)
        self.last_reward = reward
        return reward, game_over, self.score

    def check_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x > self.width - BLOCK_SIZE or pt.x < 0 or pt.y > self.game_height - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def update(self):
        self.display.fill(BLACK)

        for pt in self.snake:
            pygame.draw.rect(self.display, GREY, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, WHITE, pygame.Rect(pt.x + 4, pt.y + 4, 12, 12))

        pygame.draw.rect(self.display, INNER_RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        pygame.draw.rect(self.display, OUTER_RED, pygame.Rect(self.food.x + 4, self.food.y + 4, 12, 12))


        hud_y = self.game_height
        pygame.draw.rect(self.display, BLACK, pygame.Rect(0, hud_y, self.width, self.hud_height))

 
        info_text = f"Score: {self.score}   Reward: {getattr(self, 'last_reward', 0)}   Steps: {self.frame_iteration}"
        info_surface = font.render(info_text, True, WHITE)
        self.display.blit(info_surface, (10, hud_y + 8))

        params_text = f"LR: {self.lr:.3f}   ε: {self.epsilon}   γ: {self.gamma:.2f}"
        params_surface = font.render(params_text, True, WHITE)
        self.display.blit(params_surface, (10, hud_y + 36))


        cycle_val = getattr(self, 'game_cycle', 1)
        cycle_txt = font.render(f'Game: {cycle_val}', True, WHITE)
        cx = self.width - cycle_txt.get_width() - 12
        cy = hud_y + 8
        self.display.blit(cycle_txt, (cx, cy))

        if not getattr(self, 'managed', False):
            pygame.display.flip()

    def move(self, action):
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clockwise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]): 
            new_dir = clockwise[idx]
        elif np.array_equal(action, [0, 1, 0]):  
            new_dir = clockwise[(idx + 1) % 4]
        else: 
            new_dir = clockwise[(idx - 1) % 4]
        self.direction = new_dir

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(int(x), int(y))

class SnakeGameTwo:
    def __init__(self, width=400, height_game=400, hud_height=100, display_surface=None):
        self.lr = 0.001
        self.epsilon = 100
        self.gamma = 0.6
        self.width = width
        self.game_height = height_game
        self.hud_height = hud_height
        self.height = height_game + hud_height

        if display_surface is None:
            self.display = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption('Snake')
            self.managed = False
        else:
            self.display = display_surface
            self.managed = True

        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        self.head = Point(self.width // 2 - BLOCK_SIZE * 5, self.game_height // 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]

        self.direction2 = Direction.LEFT
        self.head2 = Point(self.width // 2 + BLOCK_SIZE * 5, self.game_height // 2)
        self.snake2 = [
            self.head2,
            Point(self.head2.x + BLOCK_SIZE, self.head2.y),
            Point(self.head2.x + 2 * BLOCK_SIZE, self.head2.y),
        ]

        self.score = 0
        self.score2 = 0
        self.food = None
        self.place_food()
        self.frame_iteration = 0
        self.last_reward1 = 0
        self.last_reward2 = 0

    def place_food(self):
        self.food = Point(
            random.randint(0, (self.width - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE,
            random.randint(0, (self.game_height - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE,
        )
        if self.food in self.snake or self.food in self.snake2:
            self.place_food()

    def step(self, action, action2):
        self.frame_iteration += 1

        self.move(action, snake_number=1)
        self.snake.insert(0, self.head)
        self.move(action2, snake_number=2)
        self.snake2.insert(0, self.head2)

        reward = 0
        reward2 = 0
        winner = None
        game_over = False

        if self.check_collision(self.head) or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            winner = "Green"
        if self.check_collision_two(self.head2) or self.frame_iteration > 100 * len(self.snake2):
            game_over = True
            reward2 = -10
            winner = "Blue" if winner is None else winner

        if self.head == self.food:
            self.score += 1
            reward = 10
            self.place_food()
        else:
            self.snake.pop()

        if self.head2 == self.food:
            self.score2 += 1
            reward2 = 10
            self.place_food()
        else:
            self.snake2.pop()

        self.update()
        self.clock.tick(SPEED)

        self.last_reward1 = reward
        self.last_reward2 = reward2
        return reward, reward2, game_over, self.score, self.score2, winner

    def check_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x > self.width - BLOCK_SIZE or pt.x < 0 or pt.y > self.game_height - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.snake[1:] or pt in self.snake2:
            return True
        return False

    def check_collision_two(self, pt=None):
        if pt is None:
            pt = self.head2
        if pt.x > self.width - BLOCK_SIZE or pt.x < 0 or pt.y > self.game_height - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.snake2[1:] or pt in self.snake:
            return True
        return False

    def update(self):
        self.display.fill(BLACK)

        for pt in self.snake:
            pygame.draw.rect(self.display, OUTER_BLUE, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, INNER_BLUE, pygame.Rect(pt.x + 4, pt.y + 4, 12, 12))
        for pt in self.snake2:
            pygame.draw.rect(self.display, OUTER_GREEN, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, INNER_GREEN, pygame.Rect(pt.x + 4, pt.y + 4, 12, 12))

        pygame.draw.rect(self.display, INNER_RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        pygame.draw.rect(self.display, OUTER_RED, pygame.Rect(self.food.x + 4, self.food.y + 4, 12, 12))

        hud_y = self.game_height
        pygame.draw.rect(self.display, BLACK, pygame.Rect(0, hud_y, self.width, self.hud_height))


        blue_color = (100, 180, 255)
        green_color = (140, 220, 140)

        bx = 12
        by = hud_y + 10


        b1 = font.render(f'Blue Score: {self.score}', True, blue_color)
        b2 = font.render(f'Reward1: {getattr(self, "last_reward1", 0)}', True, blue_color)
        self.display.blit(b1, (bx, by))
        self.display.blit(b2, (bx, by + 26))

    
        blue_col_w = max(b1.get_width(), b2.get_width()) + 36
        gx = bx + blue_col_w
        gy = by


        g1 = font.render(f'Green Score: {self.score2}', True, green_color)
        g2 = font.render(f'Reward2: {getattr(self, "last_reward2", 0)}', True, green_color)
        self.display.blit(g1, (gx, gy))
        self.display.blit(g2, (gx, gy + 26))


        steps = font.render(f'Steps: {self.frame_iteration}', True, WHITE)
        params_text = f"LR: {self.lr:.3f}   ε: {self.epsilon}   γ: {self.gamma:.2f}"
        params_surface = font.render(params_text, True, WHITE)
        cycle_val = getattr(self, 'game_cycle', 1)
        cycle_txt = font.render(f'Game: {cycle_val}', True, WHITE)


        right_pad = 12
        sx = self.width - steps.get_width() - right_pad
        psx = self.width - params_surface.get_width() - right_pad
        cx = self.width - cycle_txt.get_width() - right_pad

        sy = by
        psy = by + 26
        cy = by + 52

        self.display.blit(steps, (sx, sy))
        self.display.blit(params_surface, (psx, psy))
        self.display.blit(cycle_txt, (cx, cy))
        if not getattr(self, 'managed', False):
            pygame.display.flip()

    def move(self, action, snake_number):
        if snake_number == 1:
            cw = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
            i = cw.index(self.direction)
            if np.array_equal(action, [1, 0, 0]):
                new_dir = cw[i]
            elif np.array_equal(action, [0, 1, 0]):
                new_dir = cw[(i + 1) % 4]
            else:
                new_dir = cw[(i - 1) % 4]
            self.direction = new_dir
            x, y = self.head.x, self.head.y
            if self.direction == Direction.RIGHT:
                x += BLOCK_SIZE
            elif self.direction == Direction.LEFT:
                x -= BLOCK_SIZE
            elif self.direction == Direction.DOWN:
                y += BLOCK_SIZE
            elif self.direction == Direction.UP:
                y -= BLOCK_SIZE
            self.head = Point(int(x), int(y))
        else:
            cw = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
            i = cw.index(self.direction2)
            if np.array_equal(action, [1, 0, 0]):
                new_dir = cw[i]
            elif np.array_equal(action, [0, 1, 0]):
                new_dir = cw[(i + 1) % 4]
            else:
                new_dir = cw[(i - 1) % 4]
            self.direction2 = new_dir
            x, y = self.head2.x, self.head2.y
            if self.direction2 == Direction.RIGHT:
                x += BLOCK_SIZE
            elif self.direction2 == Direction.LEFT:
                x -= BLOCK_SIZE
            elif self.direction2 == Direction.DOWN:
                y += BLOCK_SIZE
            elif self.direction2 == Direction.UP:
                y -= BLOCK_SIZE
            self.head2 = Point(int(x), int(y))
