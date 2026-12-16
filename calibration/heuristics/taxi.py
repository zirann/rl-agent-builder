"""Hardcoded Taxi controller: breadth-first search on the known map to the passenger, pick up,
BFS to the destination, drop off. No learning.
Actions: 0=south 1=north 2=east 3=west 4=pickup 5=dropoff.
"""
from collections import deque

MAP = ["+---------+",
       "|R: | : :G|",
       "| : | : : |",
       "| : : : : |",
       "| | : | : |",
       "|Y| : |B: |",
       "+---------+"]
LOCS = [(0, 0), (0, 4), (4, 0), (4, 3)]


def neighbours(row, col):
    """(action, next_cell) pairs that actually move the taxi."""
    out = []
    if row < 4:
        out.append((0, (row + 1, col)))
    if row > 0:
        out.append((1, (row - 1, col)))
    if MAP[1 + row][2 * col + 2] == ":":
        out.append((2, (row, col + 1)))
    if MAP[1 + row][2 * col] == ":":
        out.append((3, (row, col - 1)))
    return out


def first_moves(target):
    """For every cell, the first action of a shortest path to target (BFS backwards from target)."""
    move, frontier = {target: None}, deque([target])
    while frontier:
        cell = frontier.popleft()
        for r in range(5):
            for c in range(5):
                if (r, c) not in move and any(nxt == cell for _, nxt in neighbours(r, c)):
                    move[(r, c)] = next(a for a, nxt in neighbours(r, c) if nxt == cell)
                    frontier.append((r, c))
    return move


class TaxiPolicy:
    def __init__(self):
        self.moves = [first_moves(loc) for loc in LOCS]

    def act(self, obs):
        s = int(obs)
        dest, s = s % 4, s // 4
        passenger, s = s % 5, s // 5
        cell = (s // 5, s % 5)
        target = passenger if passenger < 4 else dest
        if cell == LOCS[target]:
            return 4 if passenger < 4 else 5
        return self.moves[target][cell]


def train(env, budget, seed):
    return TaxiPolicy()
