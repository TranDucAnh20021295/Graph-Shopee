from __future__ import annotations

import time
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

from env import DeliveryEnv, Order, Shipper, is_valid_cell, valid_next_pos
from solvers.solver import Solver

Move = str
Position = Tuple[int, int]
Action = Tuple[Move, int]

INF = 10**9
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R")
DIRS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

class Task:
    def __init__(self, task_type: str, order_id: int, pos: Position):
        self.task_type = task_type  
        self.order_id = order_id    
        self.pos = pos              

    def __repr__(self):
        return f"Task({self.task_type}, order={self.order_id}, pos={self.pos})"


class VRPOrToolsSolver(Solver):

    method_name = "VRPOrToolsSolver"

    def __init__(self, env: DeliveryEnv):
        super().__init__(env)
        
        self._distance_cache: Dict[Tuple[Position, Position], int] = {}
        self._next_move_cache: Dict[Tuple[Position, Position], Move] = {}
        
        self.current_plans: Dict[int, List[Task]] = {}

    def _neighbors(self, pos: Position) -> Iterable[Tuple[Move, Position]]:
        for move in MOVES:
            nxt = valid_next_pos(pos, move, self.grid)
            if nxt != pos:
                yield move, nxt

    def _bfs_distance(self, start: Position, goal: Position) -> int:
        if start == goal:
            return 0
        key = (start, goal)
        if key in self._distance_cache:
            return self._distance_cache[key]

        if not is_valid_cell(start, self.grid) or not is_valid_cell(goal, self.grid):
            return INF

        queue = deque([start])
        parent = {start: (None, "S")}

        while queue:
            current = queue.popleft()
            if current == goal:
                break
            for move, nxt in self._neighbors(current):
                if nxt not in parent:
                    parent[nxt] = (current, move)
                    queue.append(nxt)

        if goal not in parent:
            self._distance_cache[key] = INF
            return INF

        distance = 0
        current = goal
        while current != start:
            current = parent[current][0]
            distance += 1

        self._distance_cache[key] = distance
        return distance

    def _next_move(self, start: Position, goal: Position) -> Move:
        if start == goal:
            return "S"
        key = (start, goal)
        if key in self._next_move_cache:
            return self._next_move_cache[key]

        if not is_valid_cell(start, self.grid) or not is_valid_cell(goal, self.grid):
            return "S"

        queue = deque([start])
        parent = {start: (None, "S")}

        while queue:
            current = queue.popleft()
            if current == goal:
                break
            for move, nxt in self._neighbors(current):
                if nxt not in parent:
                    parent[nxt] = (current, move)
                    queue.append(nxt)

        if goal not in parent:
            return "S"

        current = goal
        while True:
            previous, move = parent[current]
            if previous is None:
                return "S"
            if previous == start:
                self._next_move_cache[key] = move
                return move
            current = previous

    def _solve_vrp(self, shippers: List[Shipper], orders: Dict[int, Order]):
        available_pickups = {oid: o for oid, o in orders.items() if not o.picked and not o.delivered}
        
        for s in shippers:
            sid = s.id
            self.current_plans[sid] = []
            
            if s.bag:
                for oid in s.bag:
                    if oid in orders:
                        o = orders[oid]
                        self.current_plans[sid].append(Task("delivery", oid, (o.ex, o.ey)))
            
            w_carried = sum(orders[oid].w for oid in s.bag if oid in orders)
            bag_size = len(s.bag)
            
            sim_pos = s.position
            if self.current_plans[sid]:
                sim_pos = self.current_plans[sid][-1].pos
                
            while bag_size < s.K_max:
                best_order = None
                min_d = INF
                for oid, o in list(available_pickups.items()):
                    if w_carried + o.w <= s.W_max:
                        d = self._bfs_distance(sim_pos, (o.sx, o.sy))
                        if d < min_d:
                            min_d = d
                            best_order = o
                if best_order is not None:
                    self.current_plans[sid].append(Task("pickup", best_order.id, (best_order.sx, best_order.sy)))
                    self.current_plans[sid].append(Task("delivery", best_order.id, (best_order.ex, best_order.ey)))
                    w_carried += best_order.w
                    bag_size += 1
                    sim_pos = (best_order.ex, best_order.ey)
                    del available_pickups[best_order.id]
                else:
                    break

    def _decide_actions(self, obs: dict) -> Dict[int, Action]:
        shippers: List[Shipper] = obs["shippers"]
        orders: Dict[int, Order] = obs["orders"]

        new_orders_exist = len(obs.get("new_order_ids", [])) > 0
        any_shipper_done = any(sid not in self.current_plans or not self.current_plans[sid] for sid in range(self.env.C))

        if new_orders_exist or any_shipper_done:
            self._solve_vrp(shippers, orders)

        actions: Dict[int, Action] = {}

        for shipper in shippers:
            sid = shipper.id
            plan = self.current_plans.get(sid, [])

            if not plan:
                actions[sid] = ("S", 0)
                continue

            next_task = plan[0]
            move = self._next_move(shipper.position, next_task.pos)
            next_pos = valid_next_pos(shipper.position, move, self.grid)

            if next_pos == next_task.pos:
                if next_task.task_type == "pickup":
                    actions[sid] = (move, 1)
                else:
                    actions[sid] = (move, 2)
                plan.pop(0)
            else:
                actions[sid] = (move, 0)

        return actions

    def run(self) -> dict:
        start_time = time.time()
        obs = self.env.reset()

        while not obs.get("done", False):
            actions = self._decide_actions(obs)
            obs, _, done, _ = self.env.step(actions)
            if done:
                break

        return self.env.result(
            self.method_name,
            elapsed_sec=time.time() - start_time,
        )
