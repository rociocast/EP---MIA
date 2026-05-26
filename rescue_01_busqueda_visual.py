#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Proyecto: RESCUE-01 - Busqueda en una ciudad postapocaliptica procedural
Version mejorada con visualizacion en vivo y exportacion de GIF.

Ejecucion normal:
    python rescue_01_busqueda_visual.py

Ejecucion visual en ventana:
    python rescue_01_busqueda_visual.py --visual --rows 100 --cols 100 --seed 2026

Ejecucion visual mas rapida:
    python rescue_01_busqueda_visual.py --visual --step 80 --delay 0.001

Guardar GIF de las busquedas:
    python rescue_01_busqueda_visual.py --save-gif --step 80
"""

from __future__ import annotations

import argparse
import csv
import heapq
import os
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

Position = Tuple[int, int]
Grid = List[List[str]]

FREE = "."          # Calle libre
CONTAMINATED = "Z"  # Zona contaminada
BLOCKED = "X"       # Edificio colapsado
START = "R"         # Refugio
GOAL = "L"          # Laboratorio enemigo
PATH = "*"          # Ruta final

MOVE_COSTS: Dict[str, int] = {
    FREE: 1,
    CONTAMINATED: 3,
    START: 1,
    GOAL: 1,
}

MOVES: Sequence[Position] = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass
class SearchResult:
    algorithm: str
    path: List[Position]
    total_cost: float
    expanded_nodes: int
    time_ms: float
    success: bool
    explored_order: List[Position] = field(default_factory=list)

    @property
    def path_length(self) -> int:
        return len(self.path)


class LiveVisualizer:
    """Ventana simple para mostrar como avanza la busqueda."""

    def __init__(self, grid: Grid, start: Position, goal: Position, delay: float = 0.001):
        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import ListedColormap
        except ImportError as exc:
            raise ImportError("Instala matplotlib con: pip install matplotlib") from exc

        self.plt = plt
        self.ListedColormap = ListedColormap
        self.grid = grid
        self.start = start
        self.goal = goal
        self.delay = delay
        self.fig = None
        self.ax = None
        self.image = None
        self.cmap = ListedColormap([
            "#f2f2f2",  # 0 calle libre
            "#b7d7a8",  # 1 zona contaminada
            "#333333",  # 2 bloqueado
            "#ffd966",  # 3 inicio
            "#cc0000",  # 4 meta
            "#87ceeb",  # 5 nodos explorados
            "#6a5acd",  # 6 ruta final
        ])

    def base_values(self) -> List[List[int]]:
        values: List[List[int]] = []
        for r, row in enumerate(self.grid):
            numeric_row: List[int] = []
            for c, cell in enumerate(row):
                if (r, c) == self.start:
                    numeric_row.append(3)
                elif (r, c) == self.goal:
                    numeric_row.append(4)
                elif cell == FREE:
                    numeric_row.append(0)
                elif cell == CONTAMINATED:
                    numeric_row.append(1)
                elif cell == BLOCKED:
                    numeric_row.append(2)
                else:
                    numeric_row.append(0)
            values.append(numeric_row)
        return values

    def values_with_layers(
        self,
        explored: Optional[Set[Position]] = None,
        path: Optional[Sequence[Position]] = None,
    ) -> List[List[int]]:
        values = self.base_values()
        explored = explored or set()
        path_set = set(path or [])

        for r, c in explored:
            if (r, c) not in (self.start, self.goal):
                values[r][c] = 5
        for r, c in path_set:
            if (r, c) not in (self.start, self.goal):
                values[r][c] = 6
        return values

    def start_window(self, title: str) -> None:
        self.plt.ion()
        self.fig, self.ax = self.plt.subplots(figsize=(8, 8))
        self.image = self.ax.imshow(self.base_values(), cmap=self.cmap, interpolation="nearest", vmin=0, vmax=6)
        self.ax.set_title(title)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.fig.tight_layout()
        self.plt.show(block=False)
        self.plt.pause(0.1)

    def update(self, explored: Set[Position], title: str) -> None:
        if self.image is None or self.ax is None:
            return
        self.image.set_data(self.values_with_layers(explored=explored))
        self.ax.set_title(title)
        self.plt.pause(self.delay)

    def finish(self, explored: Set[Position], path: Sequence[Position], title: str) -> None:
        if self.image is None or self.ax is None:
            return
        self.image.set_data(self.values_with_layers(explored=explored, path=path))
        self.ax.set_title(title)
        self.plt.pause(1.0)

    def close(self) -> None:
        self.plt.ioff()


def in_bounds(grid: Grid, pos: Position) -> bool:
    r, c = pos
    return 0 <= r < len(grid) and 0 <= c < len(grid[0])


def is_walkable(grid: Grid, pos: Position) -> bool:
    return in_bounds(grid, pos) and grid[pos[0]][pos[1]] != BLOCKED


def movement_cost(grid: Grid, pos: Position) -> int:
    cell = grid[pos[0]][pos[1]]
    if cell == BLOCKED:
        raise ValueError("No se puede calcular costo de una celda bloqueada.")
    return MOVE_COSTS.get(cell, 1)


def neighbors(grid: Grid, pos: Position) -> Iterable[Position]:
    r, c = pos
    for dr, dc in MOVES:
        nxt = (r + dr, c + dc)
        if is_walkable(grid, nxt):
            yield nxt


def reconstruct_path(came_from: Dict[Position, Position], start: Position, goal: Position) -> List[Position]:
    if goal == start:
        return [start]
    if goal not in came_from:
        return []
    current = goal
    path = [current]
    while current != start:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def urban_risk(grid: Grid, pos: Position) -> float:
    contaminated_count = 0
    blocked_count = 0
    r, c = pos
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if not (0 <= nr < len(grid) and 0 <= nc < len(grid[0])):
                blocked_count += 1
                continue
            if grid[nr][nc] == CONTAMINATED:
                contaminated_count += 1
            elif grid[nr][nc] == BLOCKED:
                blocked_count += 1
    return 0.2 * contaminated_count + 0.5 * blocked_count


def hru_priority(grid: Grid, pos: Position, goal: Position, g_cost: float) -> Tuple[float, float, int]:
    h = manhattan(pos, goal)
    return (g_cost + h, urban_risk(grid, pos), h)


def uniform_cost_search(
    grid: Grid,
    start: Position,
    goal: Position,
    visualizer: Optional[LiveVisualizer] = None,
    visual_step: int = 50,
) -> SearchResult:
    start_time = time.perf_counter()
    frontier: List[Tuple[float, int, Position]] = []
    counter = 0
    heapq.heappush(frontier, (0.0, counter, start))
    came_from: Dict[Position, Position] = {}
    cost_so_far: Dict[Position, float] = {start: 0.0}
    visited: Set[Position] = set()
    explored_order: List[Position] = []
    expanded_nodes = 0

    if visualizer:
        visualizer.start_window("UCS: explorando nodos...")

    while frontier:
        current_cost, _, current = heapq.heappop(frontier)
        if current in visited:
            continue
        visited.add(current)
        explored_order.append(current)
        expanded_nodes += 1

        if visualizer and expanded_nodes % visual_step == 0:
            visualizer.update(visited, f"UCS | nodos expandidos: {expanded_nodes} | costo actual: {current_cost:.0f}")

        if current == goal:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            path = reconstruct_path(came_from, start, goal)
            if visualizer:
                visualizer.finish(visited, path, f"UCS finalizado | costo: {current_cost:.0f} | nodos: {expanded_nodes}")
            return SearchResult("UCS", path, current_cost, expanded_nodes, elapsed_ms, True, explored_order)

        for nxt in neighbors(grid, current):
            new_cost = current_cost + movement_cost(grid, nxt)
            if new_cost < cost_so_far.get(nxt, float("inf")):
                cost_so_far[nxt] = new_cost
                came_from[nxt] = current
                counter += 1
                heapq.heappush(frontier, (new_cost, counter, nxt))

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return SearchResult("UCS", [], float("inf"), expanded_nodes, elapsed_ms, False, explored_order)


def a_star_hru(
    grid: Grid,
    start: Position,
    goal: Position,
    visualizer: Optional[LiveVisualizer] = None,
    visual_step: int = 50,
) -> SearchResult:
    start_time = time.perf_counter()
    frontier: List[Tuple[float, float, int, int, Position]] = []
    counter = 0
    heapq.heappush(frontier, (*hru_priority(grid, start, goal, 0.0), counter, start))
    came_from: Dict[Position, Position] = {}
    cost_so_far: Dict[Position, float] = {start: 0.0}
    visited: Set[Position] = set()
    explored_order: List[Position] = []
    expanded_nodes = 0

    if visualizer:
        visualizer.start_window("A* con HRU: explorando nodos...")

    while frontier:
        _, _, _, _, current = heapq.heappop(frontier)
        if current in visited:
            continue
        visited.add(current)
        explored_order.append(current)
        expanded_nodes += 1

        if visualizer and expanded_nodes % visual_step == 0:
            visualizer.update(visited, f"A* con HRU | nodos expandidos: {expanded_nodes} | costo actual: {cost_so_far[current]:.0f}")

        if current == goal:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            path = reconstruct_path(came_from, start, goal)
            if visualizer:
                visualizer.finish(visited, path, f"A* con HRU finalizado | costo: {cost_so_far[current]:.0f} | nodos: {expanded_nodes}")
            return SearchResult("A* con HRU", path, cost_so_far[current], expanded_nodes, elapsed_ms, True, explored_order)

        for nxt in neighbors(grid, current):
            new_cost = cost_so_far[current] + movement_cost(grid, nxt)
            if new_cost < cost_so_far.get(nxt, float("inf")):
                cost_so_far[nxt] = new_cost
                came_from[nxt] = current
                counter += 1
                heapq.heappush(frontier, (*hru_priority(grid, nxt, goal, new_cost), counter, nxt))

    elapsed_ms = (time.perf_counter() - start_time) * 1000
    return SearchResult("A* con HRU", [], float("inf"), expanded_nodes, elapsed_ms, False, explored_order)


def generate_city(rows: int, cols: int, seed: int, free_probability: float = 0.65, contaminated_probability: float = 0.25, blocked_probability: float = 0.10) -> Tuple[Grid, Position, Position]:
    if rows < 2 or cols < 2:
        raise ValueError("El mapa debe tener al menos 2 filas y 2 columnas.")
    total = free_probability + contaminated_probability + blocked_probability
    if abs(total - 1.0) > 1e-9:
        raise ValueError("Las probabilidades deben sumar 1.0.")
    rng = random.Random(seed)
    grid: Grid = []
    for _ in range(rows):
        row: List[str] = []
        for _ in range(cols):
            value = rng.random()
            if value < free_probability:
                row.append(FREE)
            elif value < free_probability + contaminated_probability:
                row.append(CONTAMINATED)
            else:
                row.append(BLOCKED)
        grid.append(row)
    start = (0, 0)
    goal = (rows - 1, cols - 1)
    grid[start[0]][start[1]] = START
    grid[goal[0]][goal[1]] = GOAL
    return grid, start, goal


def has_any_path(grid: Grid, start: Position, goal: Position) -> bool:
    queue: List[Position] = [start]
    visited: Set[Position] = {start}
    head = 0
    while head < len(queue):
        current = queue[head]
        head += 1
        if current == goal:
            return True
        for nxt in neighbors(grid, current):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def generate_valid_city(rows: int, cols: int, seed: int, max_attempts: int = 100) -> Tuple[Grid, Position, Position, int]:
    for attempt in range(max_attempts):
        current_seed = seed + attempt
        grid, start, goal = generate_city(rows, cols, current_seed)
        if has_any_path(grid, start, goal):
            return grid, start, goal, current_seed
    raise RuntimeError("No se encontro un mapa valido. Cambia la semilla o reduce obstaculos.")


def overlay_path_on_text(grid: Grid, path: Sequence[Position]) -> List[str]:
    copy_grid = [row[:] for row in grid]
    for r, c in path:
        if copy_grid[r][c] not in (START, GOAL):
            copy_grid[r][c] = PATH
    return ["".join(row) for row in copy_grid]


def save_text_map(grid: Grid, path: Sequence[Position], filename: str) -> None:
    lines = overlay_path_on_text(grid, path)
    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def save_results_csv(results: Sequence[SearchResult], filename: str) -> None:
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Algoritmo", "Exito", "Nodos expandidos", "Costo total", "Tiempo ms", "Longitud del camino"])
        for result in results:
            writer.writerow([
                result.algorithm,
                "Si" if result.success else "No",
                result.expanded_nodes,
                result.total_cost if result.success else "Sin solucion",
                f"{result.time_ms:.3f}",
                result.path_length,
            ])


def print_results_table(results: Sequence[SearchResult]) -> None:
    headers = ["Algoritmo", "Exito", "Nodos expandidos", "Costo total", "Tiempo (ms)", "Longitud"]
    rows = []
    for result in results:
        rows.append([
            result.algorithm,
            "Si" if result.success else "No",
            str(result.expanded_nodes),
            str(int(result.total_cost)) if result.success and result.total_cost.is_integer() else str(result.total_cost),
            f"{result.time_ms:.3f}",
            str(result.path_length),
        ])
    all_rows = [headers] + rows
    widths = [max(len(row[i]) for row in all_rows) for i in range(len(headers))]
    def fmt(row: Sequence[str]) -> str:
        return " | ".join(row[i].ljust(widths[i]) for i in range(len(row)))
    print(fmt(headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def numeric_map(grid: Grid, path: Optional[Sequence[Position]] = None, explored: Optional[Set[Position]] = None) -> List[List[int]]:
    values: List[List[int]] = []
    path_set = set(path or [])
    explored = explored or set()
    for r, row in enumerate(grid):
        numeric_row: List[int] = []
        for c, cell in enumerate(row):
            pos = (r, c)
            if pos in path_set and cell not in (START, GOAL):
                numeric_row.append(5)
            elif pos in explored and cell not in (START, GOAL):
                numeric_row.append(6)
            elif cell == FREE:
                numeric_row.append(0)
            elif cell == CONTAMINATED:
                numeric_row.append(1)
            elif cell == BLOCKED:
                numeric_row.append(2)
            elif cell == START:
                numeric_row.append(3)
            elif cell == GOAL:
                numeric_row.append(4)
            else:
                numeric_row.append(0)
        values.append(numeric_row)
    return values


def get_project_header_text() -> str:
    return (
        "Curso: Fundamentos de la IA\n"
        "Integrantes:\n"
        "1. CASTROMONTE QUIROZ ROCIO IVETT\n"
        "2. MANTARI MARTÍNEZ MARIO FERNANDO\n"
        "3. SALCEDO MALAVER CHRISTIAN GONZALO\n"
        "Proyecto: RESCUE-01 - Diseño de Agentes de Búsqueda en Entornos Procedurales"
    )


def add_annotation_box(fig, subtitle: str) -> None:
    header = get_project_header_text()
    fig.text(
        0.02,
        0.98,
        f"{header}\n{subtitle}",
        ha="left",
        va="top",
        fontsize=8,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#ffffff", "alpha": 0.92, "edgecolor": "#999999"},
    )


def _add_inset_metadata(ax, header_text: str, map_info: str, fontsize: int = 9) -> None:
    """Draw a rounded white box with metadata inside the given Axes at top-left.

    The box is placed using axis-relative coordinates so it doesn't depend on figure layout.
    """
    ax.text(
        0.01,
        0.98,
        header_text + "\n" + map_info,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=fontsize,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#ffffff", "alpha": 0.95, "edgecolor": "#999999"},
        zorder=20,
    )


def add_academic_header(fig, main_title: str, subtitle: Optional[str] = None) -> None:
    """Draw an academic-style header on the figure.

    - Centered: title, subtitle, and compact info box stacked vertically.
    """
    header = get_project_header_text()
    fig.suptitle(
        main_title,
        x=0.5,
        y=0.975,
        fontsize=16,
        fontweight="bold",
    )
    if subtitle:
        fig.text(
            0.5,
            0.945,
            subtitle,
            ha="center",
            fontsize=10,
            color="#333333",
            transform=fig.transFigure,
            zorder=30,
        )
    fig.text(
        0.5,
        0.900,
        header,
        ha="center",
        va="top",
        fontsize=5.2,
        linespacing=0.72,
        multialignment="left",
        color="#111111",
        bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "alpha": 0.9, "edgecolor": "gray"},
        transform=fig.transFigure,
        zorder=30,
    )


def _create_figure_with_sidebar(width: float = 12, height: float = 10):
    """Helper: returns (fig, ax_panel, ax_main) with a left sidebar and main axes.

    Layout: 1x6 grid where column 0 is a narrow sidebar for metadata. Use constrained_layout
    to avoid overlap between title, colorbar and axes.
    """
    import matplotlib.pyplot as plt

    fig = plt.figure(constrained_layout=True, figsize=(width, height))
    gs = fig.add_gridspec(1, 6)
    ax_panel = fig.add_subplot(gs[:, 0])
    ax_main = fig.add_subplot(gs[:, 1:])
    return fig, ax_panel, ax_main


def save_image_with_header(grid: Grid, path: Optional[Sequence[Position]], explored: Optional[Set[Position]], filename: str, title: str, subtitle: Optional[str] = None, metrics_text: Optional[str] = None, seed: Optional[int] = None) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
    except ImportError:
        print("Aviso: matplotlib no esta instalado; no se generaran imagenes PNG.")
        return
    cmap = ListedColormap(["#f2f2f2", "#b7d7a8", "#333333", "#ffd966", "#cc0000", "#87ceeb", "#6a5acd"])
    fig, ax_main = plt.subplots(figsize=(12, 10))
    if subtitle is None:
        subtitle = f"Mapa: {len(grid)}x{len(grid[0])} | Seed: {seed if seed is not None else 'N/A'}"
    add_academic_header(fig, main_title=title, subtitle=subtitle)

    ax_main.imshow(numeric_map(grid, path=path, explored=explored), cmap=cmap, interpolation="nearest", aspect="auto", vmin=0, vmax=6)
    ax_main.set_aspect("auto")
    ax_main.set_title("")
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    if metrics_text:
        fig.subplots_adjust(top=0.76, bottom=0.12, left=0.06, right=0.92)
        fig.text(0.5, 0.045, metrics_text, ha='center', va='center', fontsize=9, transform=fig.transFigure)
    else:
        fig.subplots_adjust(top=0.78, bottom=0.08, left=0.06, right=0.92)
    fig.savefig(filename, dpi=160, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)


def save_map_image(grid: Grid, path: Optional[Sequence[Position]], filename: str, title: str, metrics_text: Optional[str] = None, seed: Optional[int] = None) -> None:
    save_image_with_header(grid, path, None, filename, title, subtitle=None, metrics_text=metrics_text, seed=seed)


def save_exploration_image(grid: Grid, result: SearchResult, filename: str, seed: Optional[int] = None) -> None:
    metrics_text = f"Método: {result.algorithm} | Nodos expandidos: {result.expanded_nodes} | Costo total: {int(result.total_cost) if result.success and isinstance(result.total_cost, (int, float)) and float(result.total_cost).is_integer() else f'{result.total_cost:.2f}'} | Tiempo: {result.time_ms:.2f} ms"
    save_image_with_header(
        grid,
        path=result.path,
        explored=set(result.explored_order),
        filename=filename,
        title=f"Exploración de {result.algorithm}",
        metrics_text=metrics_text,
        seed=seed,
    )


def save_exploration_heatmap(grid: Grid, result: SearchResult, filename: str, title: str, seed: Optional[int] = None) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    rows, cols = len(grid), len(grid[0])
    heat = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for index, pos in enumerate(result.explored_order, start=1):
        heat[pos[0]][pos[1]] = index

    fig, ax_main = plt.subplots(figsize=(12, 10))
    map_info = f"Mapa: {len(grid)}x{len(grid[0])} | Seed: {seed if seed is not None else 'N/A'}"
    add_academic_header(fig, main_title=title, subtitle=map_info)

    image = ax_main.imshow(heat, cmap="magma", interpolation="nearest", aspect="auto", origin="upper")
    ax_main.set_aspect("auto")
    ax_main.scatter(result.path[0][1], result.path[0][0], marker="o", color="#ffd966", s=90, edgecolor="#222222", label="Inicio")
    ax_main.scatter(result.path[-1][1], result.path[-1][0], marker="X", color="#cc0000", s=90, edgecolor="#222222", label="Meta")
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    ax_main.legend(loc="lower right", fontsize=9)
    cbar = fig.colorbar(image, ax=ax_main, fraction=0.046, pad=0.04)
    cbar.set_label("Orden de exploración")
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.06, right=0.92)
    metrics_text = f"Método: {result.algorithm} | Nodos expandidos: {result.expanded_nodes} | Costo total: {int(result.total_cost) if result.success and isinstance(result.total_cost, (int, float)) and float(result.total_cost).is_integer() else f'{result.total_cost:.2f}'} | Tiempo: {result.time_ms:.2f} ms"
    fig.text(0.5, 0.045, metrics_text, ha='center', va='center', fontsize=9, transform=fig.transFigure)
    fig.savefig(filename, dpi=160, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)


def save_search_gif(grid: Grid, result: SearchResult, filename: str, step: int = 80, seed: Optional[int] = None) -> None:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
        from matplotlib.colors import ListedColormap
    except ImportError:
        print("Para generar GIFs instala pillow con: pip install pillow")
        return

    cmap = ListedColormap(["#f2f2f2", "#b7d7a8", "#333333", "#ffd966", "#cc0000", "#87ceeb", "#6a5acd"])
    explored_sequence = result.explored_order
    frame_indexes = list(range(0, len(explored_sequence), max(1, step)))
    if not frame_indexes or frame_indexes[-1] != len(explored_sequence):
        frame_indexes.append(len(explored_sequence))

    fig, ax_main = plt.subplots(figsize=(12, 10))
    map_info = f"Mapa: {len(grid)}x{len(grid[0])} | Seed: {seed if seed is not None else 'N/A'}"
    add_academic_header(fig, main_title=result.algorithm, subtitle=map_info)
    dynamic_text = fig.text(0.5, 0.82, f"nodos explorados: 0", ha='center', va='top', fontsize=10, color="#333333", transform=fig.transFigure, zorder=30)

    image = ax_main.imshow(numeric_map(grid), cmap=cmap, interpolation="nearest", aspect="auto", vmin=0, vmax=6)
    ax_main.set_aspect("auto")
    ax_main.set_xticks([])
    ax_main.set_yticks([])
    ax_main.set_axis_off()

    def update(frame_number: int):
        limit = frame_indexes[frame_number]
        explored = set(explored_sequence[:limit])
        path = result.path if frame_number == len(frame_indexes) - 1 else []
        image.set_data(numeric_map(grid, path=path, explored=explored))
        dynamic_text.set_text(f"nodos explorados: {limit}")
        return [image, dynamic_text]

    anim = FuncAnimation(fig, update, frames=len(frame_indexes), interval=100, blit=False)
    try:
        fig.subplots_adjust(top=0.78, bottom=0.08, left=0.06, right=0.92)
        anim.save(filename, writer=PillowWriter(fps=10))
    except Exception as exc:
        print(f"No se pudo guardar GIF: {exc}")
    plt.close(fig)


def validate_solution(grid: Grid, path: Sequence[Position], start: Position, goal: Position) -> Tuple[bool, float]:
    if not path or path[0] != start or path[-1] != goal:
        return False, float("inf")
    cost = 0.0
    for i in range(1, len(path)):
        prev = path[i - 1]
        current = path[i]
        if current not in neighbors(grid, prev):
            return False, float("inf")
        cost += movement_cost(grid, current)
    return True, cost


def run_experiment(rows: int, cols: int, seed: int, output_dir: str, visual: bool, save_gif: bool, step: int, delay: float) -> None:
    os.makedirs(output_dir, exist_ok=True)
    print("Generando ciudad postapocaliptica procedural...")
    grid, start, goal, used_seed = generate_valid_city(rows, cols, seed)
    print(f"Mapa generado: {rows} x {cols}")
    print(f"Semilla usada: {used_seed}")
    print(f"Inicio/refugio: {start}")
    print(f"Meta/laboratorio enemigo: {goal}\n")

    print("Ejecutando UCS...")
    ucs_visualizer = LiveVisualizer(grid, start, goal, delay) if visual else None
    ucs_result = uniform_cost_search(grid, start, goal, ucs_visualizer, step)

    print("Ejecutando A* con HRU...")
    astar_visualizer = LiveVisualizer(grid, start, goal, delay) if visual else None
    astar_result = a_star_hru(grid, start, goal, astar_visualizer, step)

    results = [ucs_result, astar_result]
    print("\nTabla comparativa de resultados:")
    print_results_table(results)

    for result in results:
        if result.success:
            valid, real_cost = validate_solution(grid, result.path, start, goal)
            if not valid or abs(real_cost - result.total_cost) > 1e-9:
                raise AssertionError(f"La ruta de {result.algorithm} no es valida.")

    base_image = os.path.join(output_dir, "01_mapa_base.png")
    ucs_image = os.path.join(output_dir, "02_ruta_ucs.png")
    astar_image = os.path.join(output_dir, "03_ruta_astar_hru.png")
    ucs_exploration = os.path.join(output_dir, "04_exploracion_ucs.png")
    astar_exploration = os.path.join(output_dir, "05_exploracion_astar_hru.png")
    ucs_heatmap = os.path.join(output_dir, "06_heatmap_ucs.png")
    astar_heatmap = os.path.join(output_dir, "07_heatmap_astar_hru.png")
    ucs_text = os.path.join(output_dir, "ruta_ucs.txt")
    astar_text = os.path.join(output_dir, "ruta_astar_hru.txt")
    csv_file = os.path.join(output_dir, "resultados.csv")

    save_map_image(grid, None, base_image, "Ciudad postapocaliptica - mapa base", seed=used_seed)
    if ucs_result.success:
        ucs_metrics = f"Método: {ucs_result.algorithm} | Nodos expandidos: {ucs_result.expanded_nodes} | Costo total: {int(ucs_result.total_cost) if isinstance(ucs_result.total_cost, (int, float)) and float(ucs_result.total_cost).is_integer() else f'{ucs_result.total_cost:.2f}'} | Tiempo: {ucs_result.time_ms:.2f} ms"
        save_map_image(grid, ucs_result.path, ucs_image, "Ruta encontrada por UCS", metrics_text=ucs_metrics, seed=used_seed)
        save_exploration_image(grid, ucs_result, ucs_exploration, seed=used_seed)
        save_exploration_heatmap(grid, ucs_result, ucs_heatmap, "Heatmap de exploración UCS", seed=used_seed)
        save_text_map(grid, ucs_result.path, ucs_text)
    if astar_result.success:
        astar_metrics = f"Método: {astar_result.algorithm} | Nodos expandidos: {astar_result.expanded_nodes} | Costo total: {int(astar_result.total_cost) if isinstance(astar_result.total_cost, (int, float)) and float(astar_result.total_cost).is_integer() else f'{astar_result.total_cost:.2f}'} | Tiempo: {astar_result.time_ms:.2f} ms"
        save_map_image(grid, astar_result.path, astar_image, "Ruta encontrada por A* con HRU", metrics_text=astar_metrics, seed=used_seed)
        save_exploration_image(grid, astar_result, astar_exploration, seed=used_seed)
        save_exploration_heatmap(grid, astar_result, astar_heatmap, "Heatmap de exploración A* con HRU", seed=used_seed)
        save_text_map(grid, astar_result.path, astar_text)
    save_results_csv(results, csv_file)

    comparison_graphs = generate_comparison_graphs(results, output_dir)
    report_file = os.path.join(output_dir, "reporte_rescue_01.pdf")
    generate_pdf_report(output_dir, grid, start, goal, results, comparison_graphs, report_file, seed=used_seed)

    if save_gif:
        print("\nGenerando GIFs de exploracion...")
        save_search_gif(grid, ucs_result, os.path.join(output_dir, "08_animacion_ucs.gif"), step=step, seed=used_seed)
        save_search_gif(grid, astar_result, os.path.join(output_dir, "09_animacion_astar_hru.gif"), step=step, seed=used_seed)

    print("\nArchivos generados:")
    for file in sorted(os.listdir(output_dir)):
        print(f"- {os.path.join(output_dir, file)}")

    print("\nLeyenda visual:")
    print("- Gris claro: calle libre")
    print("- Verde: zona contaminada")
    print("- Negro: edificio colapsado")
    print("- Celeste: nodos explorados")
    print("- Morado: ruta final")
    print("- Amarillo: refugio / inicio")
    print("- Rojo: laboratorio / meta")

    if visual:
        input("\nPresiona ENTER para cerrar las ventanas...")


def plot_bar(values: Sequence[float], labels: Sequence[str], filename: str, title: str, ylabel: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax_main = plt.subplots(figsize=(10, 5))
    add_academic_header(fig, main_title=title, subtitle=None)

    bars = ax_main.bar(labels, values, color=["#1f77b4", "#ff7f0e"], edgecolor="#222222")
    ax_main.set_ylabel(ylabel)
    ax_main.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, value in zip(bars, values):
        ax_main.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(values) * 0.02 if max(values) else 0.02),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.subplots_adjust(top=0.78, bottom=0.08, left=0.06, right=0.92)
    fig.savefig(filename, dpi=160, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)


def generate_comparison_graphs(results: Sequence[SearchResult], output_dir: str) -> Dict[str, str]:
    labels = [result.algorithm for result in results]
    nodes = [result.expanded_nodes for result in results]
    costs = [result.total_cost if result.success else float("nan") for result in results]
    times = [result.time_ms for result in results]

    graph_files: Dict[str, str] = {}
    nodes_file = os.path.join(output_dir, "comparacion_nodos_expandidos.png")
    cost_file = os.path.join(output_dir, "comparacion_costo_total.png")
    time_file = os.path.join(output_dir, "comparacion_tiempo.png")
    plot_bar(nodes, labels, nodes_file, "Comparación de nodos expandidos", "Nodos expandidos")
    plot_bar(costs, labels, cost_file, "Comparación de costo total", "Costo total")
    plot_bar(times, labels, time_file, "Comparación de tiempo de ejecución", "Tiempo (ms)")
    graph_files["nodes"] = nodes_file
    graph_files["cost"] = cost_file
    graph_files["time"] = time_file
    return graph_files


def save_csv_experiments(rows: Sequence[Dict[str, object]], filename: str) -> None:
    fieldnames = ["semilla", "algoritmo", "exito", "nodos_expandidos", "costo_total", "tiempo_ms", "longitud_camino"]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for row in rows:
            writer.writerow([
                row["semilla"],
                row["algoritmo"],
                "Si" if row["exito"] else "No",
                row["nodos_expandidos"],
                row["costo_total"],
                f"{row['tiempo_ms']:.3f}",
                row["longitud_camino"],
            ])


def aggregate_experiment_stats(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    stats = {}
    for row in rows:
        algo = str(row["algoritmo"])
        stats.setdefault(algo, {"nodos": [], "costos": [], "tiempos": []})
        if row["exito"]:
            stats[algo]["nodos"].append(float(row["nodos_expandidos"]))
            stats[algo]["costos"].append(float(row["costo_total"]))
            stats[algo]["tiempos"].append(float(row["tiempo_ms"]))

    summary = {}
    for algo, values in stats.items():
        summary[algo] = {
            "promedio_nodos": statistics.mean(values["nodos"]) if values["nodos"] else 0.0,
            "min_nodos": min(values["nodos"]) if values["nodos"] else 0.0,
            "max_nodos": max(values["nodos"]) if values["nodos"] else 0.0,
            "std_nodos": statistics.pstdev(values["nodos"]) if len(values["nodos"]) > 1 else 0.0,
            "promedio_costos": statistics.mean(values["costos"]) if values["costos"] else 0.0,
            "min_costos": min(values["costos"]) if values["costos"] else 0.0,
            "max_costos": max(values["costos"]) if values["costos"] else 0.0,
            "std_costos": statistics.pstdev(values["costos"]) if len(values["costos"]) > 1 else 0.0,
            "promedio_tiempos": statistics.mean(values["tiempos"]) if values["tiempos"] else 0.0,
            "min_tiempos": min(values["tiempos"]) if values["tiempos"] else 0.0,
            "max_tiempos": max(values["tiempos"]) if values["tiempos"] else 0.0,
            "std_tiempos": statistics.pstdev(values["tiempos"]) if len(values["tiempos"]) > 1 else 0.0,
        }
    return summary


def save_summary_csv(summary: Dict[str, Dict[str, object]], filename: str) -> None:
    fieldnames = [
        "algoritmo",
        "promedio_nodos",
        "min_nodos",
        "max_nodos",
        "std_nodos",
        "promedio_costos",
        "min_costos",
        "max_costos",
        "std_costos",
        "promedio_tiempos",
        "min_tiempos",
        "max_tiempos",
        "std_tiempos",
    ]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for algo, values in summary.items():
            writer.writerow([
                algo,
                f"{values['promedio_nodos']:.2f}",
                int(values['min_nodos']),
                int(values['max_nodos']),
                f"{values['std_nodos']:.2f}",
                f"{values['promedio_costos']:.2f}",
                f"{values['min_costos']:.2f}",
                f"{values['max_costos']:.2f}",
                f"{values['std_costos']:.2f}",
                f"{values['promedio_tiempos']:.2f}",
                f"{values['min_tiempos']:.2f}",
                f"{values['max_tiempos']:.2f}",
                f"{values['std_tiempos']:.2f}",
            ])


def generate_average_charts(summary: Dict[str, Dict[str, object]], output_dir: str) -> Dict[str, str]:
    labels = list(summary.keys())
    avg_nodos = [summary[algo]["promedio_nodos"] for algo in labels]
    avg_costos = [summary[algo]["promedio_costos"] for algo in labels]
    avg_tiempos = [summary[algo]["promedio_tiempos"] for algo in labels]

    files = {}
    chart1 = os.path.join(output_dir, "promedio_nodos_expandidos.png")
    chart2 = os.path.join(output_dir, "promedio_costo_total.png")
    chart3 = os.path.join(output_dir, "promedio_tiempo.png")
    plot_bar(avg_nodos, labels, chart1, "Promedio de nodos expandidos", "Nodos")
    plot_bar(avg_costos, labels, chart2, "Promedio de costo total", "Costo")
    plot_bar(avg_tiempos, labels, chart3, "Promedio de tiempo", "Tiempo (ms)")
    files["avg_nodes"] = chart1
    files["avg_cost"] = chart2
    files["avg_time"] = chart3
    return files


def get_text_page(title: str, paragraphs: Sequence[str], width: float = 11.0, height: float = 8.5):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    text = title + "\n\n" + "\n\n".join(paragraphs)
    ax.text(0, 1, text, va="top", ha="left", fontsize=10, family="monospace")
    return fig


def insert_image_page(pdf, image_path: str, caption: str) -> None:
    import matplotlib.pyplot as plt

    if not os.path.exists(image_path):
        return
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.axis("off")
    image = plt.imread(image_path)
    ax.imshow(image)
    ax.set_title(caption, fontsize=12, pad=16)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def generate_pdf_report(
    output_dir: str,
    grid: Grid,
    start: Position,
    goal: Position,
    results: Sequence[SearchResult],
    comparison_graphs: Dict[str, str],
    filename: str,
    experiment_summary: Optional[Dict[str, Dict[str, object]]] = None,
    seed: Optional[int] = None,
) -> None:
    try:
        from matplotlib.backends.backend_pdf import PdfPages
        import matplotlib.pyplot as plt
    except ImportError:
        print("Aviso: matplotlib no esta instalado; no se generara el PDF.")
        return

    with PdfPages(filename) as pdf:
        cover_fig, cover_ax = plt.subplots(figsize=(8.5, 11))
        cover_ax.axis("off")
        cover_ax.text(0.5, 0.85, "RESCUE-01", ha="center", fontsize=24, weight="bold")
        cover_ax.text(0.5, 0.78, "Diseño de Agentes de Búsqueda en Entornos Procedurales", ha="center", fontsize=12)
        cover_ax.text(0.5, 0.72, "Curso: Fundamentos de la IA", ha="center", fontsize=12)
        cover_ax.text(0.5, 0.62, "Integrantes:", ha="center", fontsize=12)
        cover_ax.text(0.5, 0.58, "1. CASTROMONTE QUIROZ ROCIO IVETT", ha="center", fontsize=10)
        cover_ax.text(0.5, 0.54, "2. MANTARI MARTÍNEZ MARIO FERNANDO", ha="center", fontsize=10)
        cover_ax.text(0.5, 0.50, "3. SALCEDO MALAVER CHRISTIAN GONZALO", ha="center", fontsize=10)
        seed_text = f"Seed: {seed}" if seed is not None else "Seed: N/A"
        cover_ax.text(0.5, 0.40, f"Mapa: {len(grid)}x{len(grid[0])} | {seed_text} | Inicio: {start} | Meta: {goal}", ha="center", fontsize=10)
        cover_ax.text(0.5, 0.30, "Reporte automático de resultados y comparativa UCS vs A* con HRU", ha="center", fontsize=10)
        pdf.savefig(cover_fig)
        plt.close(cover_fig)

        description = get_text_page(
            "Descripción del problema",
            [
                "Se modela un entorno procedural N x M con calles libres, zonas contaminadas y edificios colapsados.",
                "El agente debe encontrar una ruta desde el refugio (R) hasta el laboratorio enemigo (L).",
                "La búsqueda compara UCS (no informada) y A* con la heurística HRU (informada).",
                "El costo de movimiento considera 1 para calle libre y 3 para zona contaminada.",
                "Los mapas generados respetan al menos una ruta válida entre inicio y meta.",
            ],
        )
        pdf.savefig(description)
        plt.close(description)

        legend_page = get_text_page(
            "Leyenda del mapa y símbolos",
            [
                "R = Refugio / inicio",
                "L = Laboratorio enemigo / meta",
                ". = Calle libre (costo 1)",
                "Z = Zona contaminada (costo 3)",
                "X = Edificio colapsado (obstáculo)",
                "* = Ruta encontrada por el algoritmo",
                "Las imágenes y GIF incluyen nodos explorados y heatmaps.",
            ],
        )
        pdf.savefig(legend_page)
        plt.close(legend_page)

        table_lines = [
            "Algoritmo | Éxito | Nodos expandidos | Costo total | Tiempo ms | Longitud camino",
        ]
        for result in results:
            table_lines.append(
                f"{result.algorithm} | {'Si' if result.success else 'No'} | {result.expanded_nodes} | {result.total_cost:.2f} | {result.time_ms:.2f} | {result.path_length}"
            )
        table_page = get_text_page("Tabla comparativa de resultados", table_lines)
        pdf.savefig(table_page)
        plt.close(table_page)

        insert_image_page(pdf, os.path.join(output_dir, "01_mapa_base.png"), "Mapa base procedural")
        insert_image_page(pdf, os.path.join(output_dir, "02_ruta_ucs.png"), "Ruta UCS")
        insert_image_page(pdf, os.path.join(output_dir, "03_ruta_astar_hru.png"), "Ruta A* con HRU")
        insert_image_page(pdf, os.path.join(output_dir, "04_exploracion_ucs.png"), "Exploración UCS")
        insert_image_page(pdf, os.path.join(output_dir, "05_exploracion_astar_hru.png"), "Exploración A* con HRU")
        insert_image_page(pdf, os.path.join(output_dir, "06_heatmap_ucs.png"), "Heatmap de exploración UCS")
        insert_image_page(pdf, os.path.join(output_dir, "07_heatmap_astar_hru.png"), "Heatmap de exploración A* con HRU")
        insert_image_page(pdf, comparison_graphs["nodes"], "Comparación de nodos expandidos")
        insert_image_page(pdf, comparison_graphs["cost"], "Comparación de costo total")
        insert_image_page(pdf, comparison_graphs["time"], "Comparación de tiempo de ejecución")

        if experiment_summary:
            summary_lines = ["Resumen estadístico de experimentos múltiples:"]
            for algo, values in experiment_summary.items():
                summary_lines.extend([
                    f"{algo}:",
                    f"  Promedio nodos = {values['promedio_nodos']:.2f}",
                    f"  Mínimo nodos = {values['min_nodos']:.0f}",
                    f"  Máximo nodos = {values['max_nodos']:.0f}",
                    f"  Desv. estándar nodos = {values['std_nodos']:.2f}",
                    f"  Promedio costo = {values['promedio_costos']:.2f}",
                    f"  Promedio tiempo = {values['promedio_tiempos']:.2f} ms",
                    "",
                ])
            summary_page = get_text_page("Resumen estadístico de experimentos", summary_lines)
            pdf.savefig(summary_page)
            plt.close(summary_page)

        conclusion_lines = []
        if results[0].expanded_nodes > results[1].expanded_nodes:
            conclusion_lines.append("A* con HRU expande menos nodos que UCS, lo que indica una búsqueda más dirigida.")
        else:
            conclusion_lines.append("UCS expande menos nodos que A* con HRU en este mapa.")
        if results[0].time_ms > results[1].time_ms:
            conclusion_lines.append("A* con HRU fue más rápido en esta simulación.")
        else:
            conclusion_lines.append("UCS fue más rápido en esta simulación.")
        if results[0].total_cost > results[1].total_cost:
            conclusion_lines.append("A* con HRU encontró una ruta de costo menor o igual al de UCS.")
        else:
            conclusion_lines.append("UCS encontró la ruta de menor costo en este caso.")

        conclusion = get_text_page("Conclusiones automáticas", conclusion_lines)
        pdf.savefig(conclusion)
        plt.close(conclusion)


def run_single_trial(rows: int, cols: int, seed: int, visual: bool, save_gif: bool, step: int, delay: float) -> Tuple[Grid, Position, Position, int, List[SearchResult]]:
    grid, start, goal, used_seed = generate_valid_city(rows, cols, seed)
    print(f"Ejecutando experimento con semilla {used_seed}...")
    ucs_visualizer = LiveVisualizer(grid, start, goal, delay) if visual else None
    ucs_result = uniform_cost_search(grid, start, goal, ucs_visualizer, step)
    astar_visualizer = LiveVisualizer(grid, start, goal, delay) if visual else None
    astar_result = a_star_hru(grid, start, goal, astar_visualizer, step)
    return grid, start, goal, used_seed, [ucs_result, astar_result]


def run_multiple_experiments(rows: int, cols: int, seed: int, experiments: int, output_dir: str, save_gif: bool, step: int) -> None:
    os.makedirs(output_dir, exist_ok=True)
    all_rows = []
    first_results = None
    first_grid = None
    first_start = None
    first_goal = None

    first_seed: Optional[int] = None
    for i in range(experiments):
        trial_seed = seed + i
        grid, start, goal, used_seed, results = run_single_trial(rows, cols, trial_seed, visual=False, save_gif=False, step=step, delay=0.0)
        if i == 0:
            first_results = results
            first_grid = grid
            first_start = start
            first_goal = goal
            first_seed = used_seed
        for result in results:
            all_rows.append({
                "semilla": trial_seed,
                "algoritmo": result.algorithm,
                "exito": result.success,
                "nodos_expandidos": result.expanded_nodes,
                "costo_total": result.total_cost if result.success else float("inf"),
                "tiempo_ms": result.time_ms,
                "longitud_camino": result.path_length,
            })

    results_file = os.path.join(output_dir, "resultados_experimentos.csv")
    save_csv_experiments(all_rows, results_file)
    summary = aggregate_experiment_stats(all_rows)
    summary_file = os.path.join(output_dir, "resumen_estadistico.csv")
    save_summary_csv(summary, summary_file)
    average_graphs = generate_average_charts(summary, output_dir)

    if first_results is not None and first_grid is not None:
        print("Guardando resultados del primer experimento para visualización...")
        base_image = os.path.join(output_dir, "01_mapa_base.png")
        ucs_image = os.path.join(output_dir, "02_ruta_ucs.png")
        astar_image = os.path.join(output_dir, "03_ruta_astar_hru.png")
        ucs_exploration = os.path.join(output_dir, "04_exploracion_ucs.png")
        astar_exploration = os.path.join(output_dir, "05_exploracion_astar_hru.png")
        ucs_heatmap = os.path.join(output_dir, "06_heatmap_ucs.png")
        astar_heatmap = os.path.join(output_dir, "07_heatmap_astar_hru.png")

        save_map_image(first_grid, None, base_image, "Mapa base del experimento 1", seed=first_seed)
        ucs_metrics = f"Método: {first_results[0].algorithm} | Nodos expandidos: {first_results[0].expanded_nodes} | Costo total: {int(first_results[0].total_cost) if isinstance(first_results[0].total_cost, (int, float)) and float(first_results[0].total_cost).is_integer() else f'{first_results[0].total_cost:.2f}'} | Tiempo: {first_results[0].time_ms:.2f} ms"
        astar_metrics = f"Método: {first_results[1].algorithm} | Nodos expandidos: {first_results[1].expanded_nodes} | Costo total: {int(first_results[1].total_cost) if isinstance(first_results[1].total_cost, (int, float)) and float(first_results[1].total_cost).is_integer() else f'{first_results[1].total_cost:.2f}'} | Tiempo: {first_results[1].time_ms:.2f} ms"
        save_map_image(first_grid, first_results[0].path, ucs_image, "Ruta UCS en experimento 1", metrics_text=ucs_metrics, seed=first_seed)
        save_map_image(first_grid, first_results[1].path, astar_image, "Ruta A* con HRU en experimento 1", metrics_text=astar_metrics, seed=first_seed)
        save_exploration_image(first_grid, first_results[0], ucs_exploration, seed=first_seed)
        save_exploration_image(first_grid, first_results[1], astar_exploration, seed=first_seed)
        save_exploration_heatmap(first_grid, first_results[0], ucs_heatmap, "Heatmap UCS experimento 1", seed=first_seed)
        save_exploration_heatmap(first_grid, first_results[1], astar_heatmap, "Heatmap A* HRU experimento 1", seed=first_seed)

    report_file = os.path.join(output_dir, "reporte_rescue_01.pdf")
    pdf_graphs = {
        "nodes": average_graphs["avg_nodes"],
        "cost": average_graphs["avg_cost"],
        "time": average_graphs["avg_time"],
    }
    if first_grid is not None and first_results is not None:
        generate_pdf_report(output_dir, first_grid, first_start, first_goal, first_results, pdf_graphs, report_file, experiment_summary=summary, seed=first_seed)

    print("\nExperimentos completados:")
    print(f"- {results_file}")
    print(f"- {summary_file}")
    print(f"- {report_file}")
    print(f"- Gráficos promedio generados en {output_dir}")

    if save_gif and first_grid is not None and first_results is not None:
        print("\nGenerando GIFs del primer experimento...")
        save_search_gif(first_grid, first_results[0], os.path.join(output_dir, "08_animacion_ucs.gif"), step=step, seed=first_seed)
        save_search_gif(first_grid, first_results[1], os.path.join(output_dir, "09_animacion_astar_hru.gif"), step=step, seed=first_seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RESCUE-01: UCS vs A* con HRU, con visualizacion y reporte academico.")
    parser.add_argument("--rows", type=int, default=100, help="Numero de filas del mapa. Por defecto: 100")
    parser.add_argument("--cols", type=int, default=100, help="Numero de columnas del mapa. Por defecto: 100")
    parser.add_argument("--seed", type=int, default=2026, help="Semilla inicial. Por defecto: 2026")
    parser.add_argument("--output", type=str, default="resultados_rescue_01", help="Carpeta de salida")
    parser.add_argument("--visual", action="store_true", help="Muestra una ventana mientras se ejecuta la busqueda")
    parser.add_argument("--save-gif", action="store_true", help="Guarda GIFs animados del proceso de busqueda")
    parser.add_argument("--experiments", type=int, default=1, help="Numero de experimentos con diferentes semillas")
    parser.add_argument("--step", type=int, default=60, help="Cada cuantos nodos se actualiza la visualizacion. Mayor = mas rapido")
    parser.add_argument("--delay", type=float, default=0.001, help="Pausa entre actualizaciones visuales")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rows < 100 or args.cols < 100:
        print("Aviso: el enunciado solicita N y M de al menos 100. Se recomienda usar 100 x 100 o mayor.")
    if args.experiments > 1:
        run_multiple_experiments(args.rows, args.cols, args.seed, args.experiments, args.output, args.save_gif, args.step)
    else:
        run_experiment(args.rows, args.cols, args.seed, args.output, args.visual, args.save_gif, args.step, args.delay)


if __name__ == "__main__":
    main()
