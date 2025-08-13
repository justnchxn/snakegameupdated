import numpy as np
import pygame
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure

BLUE = (0/255, 153/255, 255/255)
GREEN = (0/255, 255/255, 102/255)

def _to_surface(fig, width, height):
    canvas = FigureCanvas(fig)
    fig.tight_layout()
    canvas.draw()
    buf = canvas.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    surf = pygame.image.frombuffer(buf.tobytes(), (w, h), 'RGBA')
    if (w, h) != (width, height):
        surf = pygame.transform.smoothscale(surf, (width, height))
    return surf.convert_alpha()

def _style_axes(ax):
    """Apply black theme with white text/spines/grid for readability."""
    ax.figure.patch.set_facecolor('black')
    ax.set_facecolor('black')
    ax.tick_params(colors='white', labelsize=10)
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')
    ax.title.set_color('white')
    for spine in ax.spines.values():
        spine.set_color('white')
    ax.grid(True, alpha=0.25)

def make_surface(scores, mean_scores, width=400, height=400):
    """Render a single-series training plot to a pygame.Surface of given size."""
    fig = Figure(figsize=(4, 4), dpi=100)
    ax = fig.add_subplot(111)
    _style_axes(ax)

    std_deviation = float(np.std(scores)) if len(scores) > 0 else 0.0
    ax.set_title(f'Training Progress - σ: {std_deviation:.2f}')
    ax.set_xlabel('Game #')
    ax.set_ylabel('Score')

    if len(scores) > 0:
        ax.plot(range(1, len(scores)+1), scores, label='Score', color=BLUE, linewidth=2.0)
    if len(mean_scores) > 0:
        ax.plot(range(1, len(mean_scores)+1), mean_scores, label='Mean', color=(1,1,1), linewidth=2.0)
        ax.text(len(mean_scores), mean_scores[-1], f"{mean_scores[-1]:.2f}", color='white')

    leg = ax.legend(loc='upper left', fontsize=12, frameon=False, prop={'weight':'bold'})
    if leg and leg.get_frame():
        leg.get_frame().set_alpha(0.0)
        leg.get_frame().set_linewidth(0.0)
    if leg:
        texts = leg.get_texts()
        if len(texts) >= 1: texts[0].set_color(BLUE)
        if len(texts) >= 2: texts[1].set_color('white')

    return _to_surface(fig, width, height)

def make_surface_two(score_one, score_two, mean_score_one, mean_score_two, width=400, height=400):
    """Render a two-series training plot to a pygame.Surface of given size."""
    fig = Figure(figsize=(4, 4), dpi=100)
    ax = fig.add_subplot(111)
    _style_axes(ax)

    std_dev1 = float(np.std(score_one)) if len(score_one) > 0 else 0.0
    std_dev2 = float(np.std(score_two)) if len(score_two) > 0 else 0.0
    ax.set_title(f'Two-Agent Progress - σ1: {std_dev1:.2f}, σ2: {std_dev2:.2f}')
    ax.set_xlabel('Game #')
    ax.set_ylabel('Score')

    if len(score_one) > 0:
        ax.plot(range(1, len(score_one)+1), score_one, label='Blue Score', color=BLUE, linewidth=2.0)
    if len(score_two) > 0:
        ax.plot(range(1, len(score_two)+1), score_two, label='Green Score', color=GREEN, linewidth=2.0)
    if len(mean_score_one) > 0:
        ax.plot(range(1, len(mean_score_one)+1), mean_score_one, label='Mean 1', color='white', linewidth=2.0)
        ax.text(len(mean_score_one), mean_score_one[-1], f"{mean_score_one[-1]:.2f}", color='white')
    if len(mean_score_two) > 0:
        ax.plot(range(1, len(mean_score_two)+1), mean_score_two, label='Mean 2', color='white', linewidth=2.0)
        ax.text(len(mean_score_two), mean_score_two[-1], f"{mean_score_two[-1]:.2f}", color='white')

    leg = ax.legend(loc='upper left', fontsize=12, frameon=False, prop={'weight':'bold'})
    if leg and leg.get_frame():
        leg.get_frame().set_alpha(0.0)
        leg.get_frame().set_linewidth(0.0)
    if leg:
        texts = leg.get_texts()
        for t in texts:
            label = t.get_text().lower()
            if 'blue' in label:
                t.set_color(BLUE)
            elif 'green' in label:
                t.set_color(GREEN)
            else:
                t.set_color('white')

    return _to_surface(fig, width, height)
