"""
dstar_open_order.py

The OPEN cells immediately after replan() rebuilds the priority queue in the
scenario of dstar_path_planning.py, numbered by the initial-search order (4)
and the repair order (5). The planner's queue is inspected before repair starts.

Author: Lenin Mookiah
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

import figure_style as style

COMPONENTS = Path(__file__).absolute().parents[3] / "src" / "components"
COMPONENT_FOLDERS = (
    "state", "obstacle", "mapping/grid", "visualization", "common", "plan/dstar"
)
for folder in COMPONENT_FOLDERS:
    sys.path.append(str(COMPONENTS / folder))
from binary_occupancy_grid import BinaryOccupancyGrid
from dstar_path_planner import DStarPathPlanner, _Tag
from min_max import MinMax
from obstacle import Obstacle
from obstacle_list import ObstacleList
from state import State

# The map, start, goal and new obstacle of dstar_path_planning.py
X_LIM, Y_LIM = MinMax(-5, 55), MinMax(-20, 25)
RESOLUTION = 0.5  # size of a cell [m]
CLEARANCE = 1.5  # margin added around the static obstacles [m]
START, GOAL = (0, 0), (50, -10)  # [m]
DYNAMIC_HALF_WIDTH = 1.5  # [m]
DYNAMIC_HALF_HEIGHT = 5.0  # [m]
NUMBERED_CELLS = 10


def obstacle_cells(planner: DStarPathPlanner, center_x: float,
                   center_y: float) -> list[tuple[int, int]]:
    """Return the dynamic-obstacle cells as (row, column), matching the simulation."""

    cells = []
    for world_x in np.arange(center_x - DYNAMIC_HALF_WIDTH,
                             center_x + DYNAMIC_HALF_WIDTH, planner.resolution):
        for world_y in np.arange(center_y - DYNAMIC_HALF_HEIGHT,
                                 center_y + DYNAMIC_HALF_HEIGHT, planner.resolution):
            row = int((world_y - planner.y_range[0]) / planner.resolution)
            column = int((world_x - planner.x_range[0]) / planner.resolution)
            if 0 <= row < planner.rows and 0 <= column < planner.cols:
                cells.append((row, column))
    return cells


class _QueueRebuilt(Exception):
    """Stop replan() at its first state processing call."""


def inspect_rebuilt_open(
        planner: DStarPathPlanner,
        current: tuple[int, int],
) -> list[tuple[int, int]]:
    """Return OPEN cells immediately after replan() rebuilds its queue."""

    rebuilt_open = []
    original_process_state = planner._process_state

    def capture_before_processing() -> float:
        nonlocal rebuilt_open
        # replan() has replaced stale heap entries with one entry per OPEN cell.
        rebuilt_open = [entry[3] for entry in planner._open_list]
        raise _QueueRebuilt

    planner._process_state = capture_before_processing
    try:
        planner.replan(current_pos_idx=current)
    except _QueueRebuilt:
        pass
    finally:
        planner._process_state = original_process_state

    assert len(rebuilt_open) == int(np.count_nonzero(planner.tag == _Tag.OPEN))
    assert len(rebuilt_open) == len(set(rebuilt_open))
    return rebuilt_open


def ordered_cells(
        planner: DStarPathPlanner,
        cells: list[tuple[int, int]],
        k_first: bool,
) -> list[tuple[int, int]]:
    """Order cells by equation (4), or by equation (5) when k_first is true."""

    if k_first:
        return sorted(cells, key=lambda cell: (
            planner.k[cell], planner._heuristic(cell), cell[0], cell[1]
        ))
    return sorted(cells, key=lambda cell: (
        planner.k[cell] + planner._heuristic(cell), cell[0], cell[1]
    ))


def cell_center(cell: tuple[int, int]) -> tuple[float, float]:
    """Return the world-coordinate center of a (row, column) cell."""

    row, column = cell
    return (
        X_LIM.min_value() + (column + 0.5) * RESOLUTION,
        Y_LIM.min_value() + (row + 0.5) * RESOLUTION,
    )


def outline_obstacle(
        ax: plt.Axes,
        cells: list[tuple[int, int]],
        linewidth: float = 1.8,
) -> None:
    """Outline a rectangular group of (row, column) obstacle cells."""

    rows, columns = zip(*cells)
    lower_x = X_LIM.min_value() + min(columns) * RESOLUTION
    lower_y = Y_LIM.min_value() + min(rows) * RESOLUTION
    width = (max(columns) - min(columns) + 1) * RESOLUTION
    height = (max(rows) - min(rows) + 1) * RESOLUTION
    ax.add_patch(Rectangle(
        (lower_x, lower_y), width, height, fill=False,
        edgecolor=style.OBSTACLE, linewidth=linewidth, zorder=3,
    ))


def draw(
        ax: plt.Axes,
        planner: DStarPathPlanner,
        order: list[tuple[int, int]],
        new_obstacle: list[tuple[int, int]],
        current: tuple[int, int],
        title: str,
) -> None:
    """Draw every OPEN cell and number the first cells in one ordering."""

    image = np.ones(planner.grid.shape + (3,))
    image[planner.grid == 0.75] = 0.82
    image[planner.grid == 1.0] = to_rgb(style.OBSTACLE)
    for row, column in order:
        image[row, column] = (
            0.55 * np.ones(3) + 0.45 * np.array(to_rgb(style.ESTIMATE))
        )
    for row, column in order[:NUMBERED_CELLS]:
        image[row, column] = to_rgb(style.ESTIMATE)
    ax.imshow(
        image,
        origin="lower",
        interpolation="nearest",
        extent=(X_LIM.min_value(), X_LIM.max_value(),
                Y_LIM.min_value(), Y_LIM.max_value()),
    )
    outline_obstacle(ax, new_obstacle)

    numbered = order[:NUMBERED_CELLS]
    rows = [cell[0] for cell in numbered]
    columns = [cell[1] for cell in numbered]
    inset = ax.inset_axes([0.53, 0.57, 0.46, 0.40])
    inset.imshow(
        image,
        origin="lower",
        interpolation="nearest",
        extent=(X_LIM.min_value(), X_LIM.max_value(),
                Y_LIM.min_value(), Y_LIM.max_value()),
    )
    inset.set_xlim(
        X_LIM.min_value() + min(columns) * RESOLUTION - RESOLUTION,
        X_LIM.min_value() + (max(columns) + 1) * RESOLUTION + RESOLUTION,
    )
    inset.set_ylim(
        Y_LIM.min_value() + min(rows) * RESOLUTION - RESOLUTION,
        Y_LIM.min_value() + (max(rows) + 1) * RESOLUTION + RESOLUTION,
    )
    for number, cell in enumerate(numbered, start=1):
        x, y = cell_center(cell)
        inset.text(x, y, str(number), ha="center", va="center", fontsize=6,
                   color="white", fontweight="bold")
    outline_obstacle(inset, new_obstacle, linewidth=1.2)
    inset.tick_params(labelsize=7)
    ax.indicate_inset_zoom(inset, edgecolor=style.COURSE)

    current_x, current_y = cell_center(current)
    ax.plot(current_x, current_y, "o", color=style.VEHICLE, markersize=6)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_title(title)


# The planner writes map files, so keep them in a temporary folder.
with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
    map_path = str(Path(folder) / "map.json")
    occupancy_grid = BinaryOccupancyGrid(
        X_LIM, Y_LIM, resolution=RESOLUTION, clearance=CLEARANCE, map_path=map_path
    )
    obstacles = ObstacleList()
    obstacles.add_obstacle(
        Obstacle(State(x_m=10.0, y_m=15.0), length_m=10, width_m=8)
    )
    obstacles.add_obstacle(
        Obstacle(State(x_m=40.0, y_m=0.0), length_m=2, width_m=10)
    )
    occupancy_grid.add_object(obstacles)
    occupancy_grid.save_map()

    planner = DStarPathPlanner(START, GOAL, map_path, x_lim=X_LIM, y_lim=Y_LIM)
    initial_path = list(planner.path)
    block_index = len(initial_path) * 4 // 10
    block_column, block_row = initial_path[block_index]
    block_x = planner.x_range[0] + block_column * planner.resolution
    block_y = planner.y_range[0] + block_row * planner.resolution
    new_obstacle = obstacle_cells(planner, block_x, block_y)
    vehicle_step = max(1, block_index // 2)
    current_column, current_row = initial_path[vehicle_step]
    current_row_column = (current_row, current_column)

    planner.update_obstacles(new_obstacle)
    open_cells = inspect_rebuilt_open(planner, current_row_column)

ORDER_4 = ordered_cells(planner, open_cells, k_first=False)
ORDER_5 = ordered_cells(planner, open_cells, k_first=True)
OPEN_CELLS = len(open_cells)
NEW_OBSTACLE_CELLS = set(new_obstacle)
NEW_OBSTACLE_OPEN_CELLS = sum(
    planner.tag[cell] == _Tag.OPEN for cell in NEW_OBSTACLE_CELLS
)

assert all(planner.grid[cell] == 1.0 for cell in NEW_OBSTACLE_CELLS)
assert NEW_OBSTACLE_OPEN_CELLS == len(NEW_OBSTACLE_CELLS)
assert all(cell in NEW_OBSTACLE_CELLS for cell in ORDER_4[:NUMBERED_CELLS])

fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
draw(
    axes[0], planner, ORDER_4, new_obstacle, current_row_column,
    r"Order (4): $k+h_v$",
)
draw(
    axes[1], planner, ORDER_5, new_obstacle, current_row_column,
    r"Order (5): $(k,h_v)$",
)
axes[0].set_ylabel("y [m]")
fig.tight_layout()

if __name__ == "__main__":
    print(f"OPEN after rebuild: {OPEN_CELLS} cells")
    print(
        f"new-obstacle cells on OPEN: {NEW_OBSTACLE_OPEN_CELLS} of "
        f"{len(NEW_OBSTACLE_CELLS)}"
    )
    for equation, order in ((4, ORDER_4), (5, ORDER_5)):
        print(f"first {NUMBERED_CELLS} by order ({equation}):")
        for number, cell in enumerate(order[:NUMBERED_CELLS], start=1):
            row, column = cell
            print(
                f"  {number:2}: ({column:3}, {row:2}), "
                f"k={planner.k[cell]:6.3f}, h_v={planner._heuristic(cell):6.3f}"
            )
