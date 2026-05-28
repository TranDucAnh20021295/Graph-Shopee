from __future__ import annotations

import time
import heapq
from collections import deque
from typing import Dict, List, Optional, Tuple, Set, Iterable

from env import (
    DeliveryEnv, Order, Shipper, is_valid_cell, valid_next_pos,
    delivery_reward, move_cost
)
from solvers.solver import Solver

Move = str                  
Position = Tuple[int, int]  
Action = Tuple[Move, int]   

INF = 10**9                 
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R", "S") 
DIRS = {"S": (0, 0), "U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}

class Task:
    def __init__(self, task_type: str, order_id: int, pos: Position):
        self.task_type = task_type  
        self.order_id = order_id    
        self.pos = pos              

    def __repr__(self):
        return f"Task({self.task_type}, order={self.order_id}, pos={self.pos})"


class VertexConstraint:
    def __init__(self, agent_id: int, pos: Position, t: int):
        self.agent_id = agent_id
        self.pos = pos
        self.t = t

    def __repr__(self):
        return f"VertexConstraint(agent={self.agent_id}, pos={self.pos}, t={self.t})"


class EdgeConstraint:
    def __init__(self, agent_id: int, pos1: Position, pos2: Position, t: int):
        self.agent_id = agent_id
        self.pos1 = pos1
        self.pos2 = pos2
        self.t = t

    def __repr__(self):
        return f"EdgeConstraint(agent={self.agent_id}, pos1={self.pos1}, pos2={self.pos2}, t={self.t})"


class SpaceTimeState:
    def __init__(self, pos: Position, t: int, g_score: int, h_score: int, parent: Optional[SpaceTimeState] = None, move: Move = "S"):
        self.pos = pos
        self.t = t
        self.g_score = g_score
        self.h_score = h_score
        self.f_score = g_score + h_score
        self.parent = parent
        self.move = move

    def __lt__(self, other: SpaceTimeState) -> bool:
        return self.f_score < other.f_score


class HighLevelNode:
    def __init__(self, constraints: List[VertexConstraint | EdgeConstraint], paths: Dict[int, List[Tuple[Position, Move]]]):
        self.constraints = constraints
        self.paths = paths
        self.cost = sum(len(path) for path in paths.values())

    def __lt__(self, other: HighLevelNode) -> bool:
        return self.cost < other.cost


class MAPDCBSSolver(Solver):

    method_name = "MAPDCBSSolver"

    def __init__(self, env: DeliveryEnv):
        super().__init__(env)
        
        self._distance_cache: Dict[Tuple[Position, Position], int] = {}
        self._bfs_cache: Dict[Tuple[Position, Position], Dict[Position, Tuple[Optional[Position], Move]]] = {}
        
        self.current_plans: Dict[int, List[Task]] = {}
        self.detailed_paths: Dict[int, List[Tuple[Position, Move]]] = {}

    def _neighbors(self, pos: Position) -> Iterable[Tuple[Move, Position]]:
        for move in MOVES:
            dr, dc = DIRS[move]
            nxt = (pos[0] + dr, pos[1] + dc)
            if is_valid_cell(nxt, self.grid):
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
            for move in ("U", "D", "L", "R"):
                dr, dc = DIRS[move]
                nxt = (current[0] + dr, current[1] + dc)
                if is_valid_cell(nxt, self.grid) and nxt not in parent:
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

    def _low_level_search(self, agent_id: int, start: Position, goal: Position, constraints: List[VertexConstraint | EdgeConstraint], start_time: int, window: int) -> Optional[List[Tuple[Position, Move]]]:
        vertex_constraints: Set[Tuple[Position, int]] = set()
        edge_constraints: Set[Tuple[Position, Position, int]] = set()

        for c in constraints:
            if c.agent_id == agent_id:
                if isinstance(c, VertexConstraint):
                    vertex_constraints.add((c.pos, c.t))
                elif isinstance(c, EdgeConstraint):
                    edge_constraints.add((c.pos1, c.pos2, c.t))

        h_start = self._bfs_distance(start, goal)
        start_state = SpaceTimeState(start, start_time, 0, h_start)
        
        open_list: List[SpaceTimeState] = []
        heapq.heappush(open_list, start_state)
        
        closed_set: Set[Tuple[Position, int]] = set()

        max_expansions = 1000
        expansions = 0

        while open_list and expansions < max_expansions:
            current = heapq.heappop(open_list)
            expansions += 1

            if current.pos == goal or (current.t - start_time) >= window:
                path = []
                curr = current
                while curr.parent is not None:
                    path.append((curr.pos, curr.move))
                    curr = curr.parent
                path.reverse()
                return path

            state_key = (current.pos, current.t)
            if state_key in closed_set:
                continue
            closed_set.add(state_key)

            for move, nxt in self._neighbors(current.pos):
                nxt_t = current.t + 1

                if (nxt, nxt_t) in vertex_constraints:
                    continue

                if (current.pos, nxt, current.t) in edge_constraints:
                    continue

                h_val = self._bfs_distance(nxt, goal)
                step_cost = 1 if move != "S" else 2 
                
                nxt_state = SpaceTimeState(
                    nxt, nxt_t, 
                    current.g_score + step_cost, 
                    h_val, 
                    parent=current, 
                    move=move
                )
                heapq.heappush(open_list, nxt_state)

        return [(start, "S")]

    def _high_level_cbs(self, shippers: List[Shipper], goals: Dict[int, Position], window: int) -> Dict[int, List[Tuple[Position, Move]]]:
        initial_constraints: List[VertexConstraint | EdgeConstraint] = []
        initial_paths: Dict[int, List[Tuple[Position, Move]]] = {}

        for s in shippers:
            path = self._low_level_search(s.id, s.position, goals[s.id], initial_constraints, self.env.t, window)
            initial_paths[s.id] = path or [(s.position, "S")]

        root = HighLevelNode(initial_constraints, initial_paths)
        
        open_tree: List[HighLevelNode] = []
        heapq.heappush(open_tree, root)

        max_iterations = 80
        iterations = 0

        while open_tree and iterations < max_iterations:
            current_node = heapq.heappop(open_tree)
            iterations += 1

            conflict = None
            paths = current_node.paths
            agent_ids = list(paths.keys())

            for i in range(len(agent_ids)):
                for j in range(i + 1, len(agent_ids)):
                    a1 = agent_ids[i]
                    a2 = agent_ids[j]
                    p1 = paths[a1]
                    p2 = paths[a2]

                    max_len = max(len(p1), len(p2))
                    for step in range(max_len):
                        t = self.env.t + step + 1
                        
                        pos1 = p1[step][0] if step < len(p1) else p1[-1][0]
                        pos2 = p2[step][0] if step < len(p2) else p2[-1][0]

                        if pos1 == pos2:
                            conflict = ("vertex", a1, a2, pos1, t)
                            break

                        if step > 0:
                            prev_pos1 = p1[step-1][0] if (step-1) < len(p1) else p1[-1][0]
                            prev_pos2 = p2[step-1][0] if (step-1) < len(p2) else p2[-1][0]
                            if prev_pos1 == pos2 and prev_pos2 == pos1:
                                conflict = ("edge", a1, a2, prev_pos1, prev_pos2, t - 1)
                                break
                    if conflict:
                        break
                if conflict:
                    break

            if not conflict:
                return paths

            if conflict[0] == "vertex":
                _, a1, a2, pos, t = conflict
                c1 = VertexConstraint(a1, pos, t)
                c2 = VertexConstraint(a2, pos, t)
            else:
                _, a1, a2, pos1, pos2, t = conflict
                c1 = EdgeConstraint(a1, pos1, pos2, t)
                c2 = EdgeConstraint(a2, pos2, pos1, t)

            branch1_constraints = current_node.constraints + [c1]
            branch1_paths = dict(paths)
            new_path1 = self._low_level_search(a1, next(s.position for s in shippers if s.id == a1), goals[a1], branch1_constraints, self.env.t, window)
            branch1_paths[a1] = new_path1 or [(next(s.position for s in shippers if s.id == a1), "S")]
            heapq.heappush(open_tree, HighLevelNode(branch1_constraints, branch1_paths))

            branch2_constraints = current_node.constraints + [c2]
            branch2_paths = dict(paths)
            new_path2 = self._low_level_search(a2, next(s.position for s in shippers if s.id == a2), goals[a2], branch2_constraints, self.env.t, window)
            branch2_paths[a2] = new_path2 or [(next(s.position for s in shippers if s.id == a2), "S")]
            heapq.heappush(open_tree, HighLevelNode(branch2_constraints, branch2_paths))

        return root.paths

    def _decide_actions(self, obs: dict) -> Dict[int, Action]:
        shippers: List[Shipper] = obs["shippers"]
        orders: Dict[int, Order] = obs["orders"]

        new_orders_exist = len(obs.get("new_order_ids", [])) > 0
        any_shipper_done = any(sid not in self.current_plans or not self.current_plans[sid] for sid in range(self.env.C))

        if new_orders_exist or any_shipper_done:
            available_pickups = {oid: o for oid, o in orders.items() if not o.picked and not o.delivered}
            
            for s in shippers:
                sid = s.id
                if sid not in self.current_plans:
                    self.current_plans[sid] = []

                if not self.current_plans[sid]:
                    if s.bag:
                        for oid in s.bag:
                            if oid in orders:
                                o = orders[oid]
                                self.current_plans[sid].append(Task("delivery", oid, (o.ex, o.ey)))
                    
                    if not self.current_plans[sid] and len(s.bag) < s.K_max:
                        best_order = None
                        min_d = INF
                        
                        w_carried = sum(orders[oid].w for oid in s.bag if oid in orders)
                        
                        for oid, o in list(available_pickups.items()):
                            if w_carried + o.w <= s.W_max:
                                d = self._bfs_distance(s.position, (o.sx, o.sy))
                                if d < min_d:
                                    min_d = d
                                    best_order = o
                                    
                        if best_order is not None:
                            self.current_plans[sid].append(Task("pickup", best_order.id, (best_order.sx, best_order.sy)))
                            del available_pickups[best_order.id]

            goals: Dict[int, Position] = {}
            for s in shippers:
                sid = s.id
                plan = self.current_plans.get(sid, [])
                goals[sid] = plan[0].pos if plan else s.position

            cbs_paths = self._high_level_cbs(shippers, goals, window=8)
            
            for sid in range(self.env.C):
                if sid in cbs_paths:
                    self.detailed_paths[sid] = list(cbs_paths[sid])
                else:
                    self.detailed_paths[sid] = []

        actions: Dict[int, Action] = {}

        for shipper in sorted(shippers, key=lambda s: s.id):
            sid = shipper.id
            path = self.detailed_paths.get(sid, [])
            plan = self.current_plans.get(sid, [])

            if not path or not plan:
                actions[sid] = ("S", 0)
                continue

            next_pos_cbs, move = path.pop(0)
            next_task = plan[0]

            if next_pos_cbs == next_task.pos:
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
            obs, reward, done, info = self.env.step(actions)
            if done:
                break 

        return self.env.result(
            self.method_name,
            elapsed_sec=time.time() - start_time,
        )
