from __future__ import annotations

import time
import random
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple

from env import (
    DeliveryEnv, Order, Shipper, is_valid_cell, valid_next_pos,
    delivery_reward, move_cost
)
from solvers.solver import Solver

Move = str                  
Position = Tuple[int, int]  
Action = Tuple[Move, int]   

INF = 10**9                 
MOVES: Tuple[Move, ...] = ("U", "D", "L", "R")  

class Task:
    def __init__(self, task_type: str, order_id: int, pos: Position):
        self.task_type = task_type  
        self.order_id = order_id    
        self.pos = pos              

    def __repr__(self):
        return f"Task({self.task_type}, order={self.order_id}, pos={self.pos})"


class ACOSolver(Solver):

    method_name = "ACOSolver" 

    def __init__(self, env: DeliveryEnv):
        super().__init__(env)
        
        self._distance_cache: Dict[Tuple[Position, Position], int] = {}
        self._next_move_cache: Dict[Tuple[Position, Position], Move] = {}
        self.pheromone: Dict[Tuple[Position, Position], float] = {}

        self.alpha = 1.0       
        self.beta = 2.5        
        self.rho = 0.1         
        self.Q = 5.0           
        self.tau_min = 0.1     
        self.tau_max = 10.0    
        
        self.n_ants = 5        
        self.n_iterations = 3  

        self.current_plans: Dict[int, List[Task]] = {}

    def _neighbors(self, pos: Position) -> Iterable[Tuple[Move, Position]]:
        for move in MOVES:
            nxt = valid_next_pos(pos, move, self.grid)
            if nxt != pos: 
                yield move, nxt 

    def _bfs_parents(self, start: Position, goal: Position) -> Optional[Dict[Position, Tuple[Optional[Position], Move]]]:
        if not is_valid_cell(start, self.grid) or not is_valid_cell(goal, self.grid):
            return None

        queue: deque[Position] = deque([start]) 
        parent: Dict[Position, Tuple[Optional[Position], Move]] = {start: (None, "S")}

        while queue:
            current = queue.popleft() 
            if current == goal: 
                return parent

            for move, nxt in self._neighbors(current): 
                if nxt in parent: 
                    continue
                parent[nxt] = (current, move) 
                queue.append(nxt) 
        return None

    def _distance(self, start: Position, goal: Position) -> int:
        if start == goal: 
            return 0
        key = (start, goal)
        if key in self._distance_cache: 
            return self._distance_cache[key] 

        parent = self._bfs_parents(start, goal) 
        if parent is None or goal not in parent: 
            self._distance_cache[key] = INF 
            return INF

        distance = 0
        current = goal
        while current != start: 
            previous, _ = parent[current]
            if previous is None:
                self._distance_cache[key] = INF
                return INF
            current = previous
            distance += 1 

        self._distance_cache[key] = distance 
        return distance

    def _next_move(self, start: Position, goal: Position) -> Move:
        if start == goal: 
            return "S"
        key = (start, goal)
        if key in self._next_move_cache: 
            return self._next_move_cache[key]

        parent = self._bfs_parents(start, goal) 
        if parent is None or goal not in parent: 
            self._next_move_cache[key] = "S" 
            return "S"

        current = goal
        while True: 
            previous, move = parent[current]
            if previous is None:
                self._next_move_cache[key] = "S"
                return "S"
            if previous == start: 
                self._next_move_cache[key] = move 
                return move
            current = previous 

    def _get_pheromone(self, pos1: Position, pos2: Position) -> float:
        key = (pos1, pos2)
        if key in self.pheromone:
            return self.pheromone[key] 
        return 1.0

    def _set_pheromone(self, pos1: Position, pos2: Position, val: float):
        if val > self.tau_max:
            val = self.tau_max
            
        if val < self.tau_min:
            val = self.tau_min
            
        self.pheromone[(pos1, pos2)] = val

    def _evaluate_routes(self, routes: Dict[int, List[Task]], shippers: List[Shipper], orders: Dict[int, Order]) -> float:
        net_reward = 0.0 
        T_max = self.env.T 

        for shipper in shippers:
            sid = shipper.id
            pos = shipper.position
            bag = list(shipper.bag) 
            t = self.env.t          
            shipper_w_max = shipper.W_max

            tasks = routes.get(sid, [])
            for task in tasks:
                d = self._distance(pos, task.pos) 
                if d >= INF:
                    return -INF 

                w_carried = 0.0
                for oid in bag:
                    if oid in orders:
                        w_carried += orders[oid].w
                        
                cost_per_step = move_cost(w_carried, shipper_w_max) 
                net_reward += d * cost_per_step 

                t_arrival = t + max(1, d)

                if task.task_type == "pickup":
                    bag.append(task.order_id)
                elif task.task_type == "delivery":
                    if task.order_id in bag:
                        bag.remove(task.order_id)
                    if task.order_id in orders:
                        order = orders[task.order_id]
                        reward = delivery_reward(order, t_arrival, T_max)
                        net_reward += reward

                pos = task.pos 
                t = t_arrival  

        return net_reward 

    def _construct_ant_solution(self, shippers: List[Shipper], orders: Dict[int, Order]) -> Dict[int, List[Task]]:
        routes: Dict[int, List[Task]] = {}
        for s in shippers:
            routes[s.id] = []

        shipper_states = {}
        for s in shippers:
            shipper_states[s.id] = {
                "pos": s.position,
                "bag": list(s.bag),
                "time": self.env.t,
                "W_max": s.W_max,
                "K_max": s.K_max,
            }

        available_pickups = {}
        for oid, o in orders.items():
            if not o.picked and not o.delivered:
                available_pickups[oid] = o

        while True:
            sid = None
            min_time = INF
            for s_id, state_info in shipper_states.items():
                s_time = state_info["time"]
                if s_time < min_time:
                    min_time = s_time
                    sid = s_id
                    
            if min_time >= self.env.T:
                break
                
            state = shipper_states[sid]
            pos = state["pos"]
            bag = state["bag"]
            time_now = state["time"]

            candidates: List[Task] = []

            for oid in bag:
                if oid in orders:
                    o = orders[oid]
                    candidates.append(Task("delivery", oid, (o.ex, o.ey)))

            w_carried = 0.0
            for oid in bag:
                if oid in orders:
                    w_carried += orders[oid].w
                    
            if len(bag) < state["K_max"]: 
                for oid, o in list(available_pickups.items()):
                    if w_carried + o.w <= state["W_max"]: 
                        candidates.append(Task("pickup", oid, (o.sx, o.sy)))

            if not candidates:
                state["time"] = self.env.T
                continue

            probs = []
            valid_candidates = []

            for task in candidates:
                d = self._distance(pos, task.pos) 
                if d >= INF:
                    continue 

                est_arrival = time_now + max(1, d)
                order = orders[task.order_id]

                if task.task_type == "pickup":
                    priority_factor = order.p 
                    heuristic_val = priority_factor / (d + 1)
                else:
                    reward = delivery_reward(order, est_arrival, self.env.T)
                    heuristic_val = reward / (d + 1) 

                pheromone_val = self._get_pheromone(pos, task.pos)
                score = (pheromone_val ** self.alpha) * (heuristic_val ** self.beta)
                probs.append(score)
                valid_candidates.append(task)

            if not valid_candidates:
                state["time"] = self.env.T
                continue

            total_prob = sum(probs)
            if total_prob > 0:
                normalized_probs = []
                for p in probs:
                    normalized_probs.append(p / total_prob)
                chosen_task = random.choices(valid_candidates, weights=normalized_probs, k=1)[0]
            else:
                chosen_task = random.choice(valid_candidates) 

            d = self._distance(pos, chosen_task.pos)
            state["time"] += max(1, d) 
            state["pos"] = chosen_task.pos 

            if chosen_task.task_type == "pickup":
                state["bag"].append(chosen_task.order_id) 
                if chosen_task.order_id in available_pickups:
                    del available_pickups[chosen_task.order_id] 
            else:
                if chosen_task.order_id in state["bag"]:
                    state["bag"].remove(chosen_task.order_id) 

            routes[sid].append(chosen_task) 

        return routes 

    def _optimize_routes(self, obs: dict) -> Dict[int, List[Task]]:
        shippers: List[Shipper] = obs["shippers"]
        orders: Dict[int, Order] = obs["orders"]

        if not orders:
            return {}

        best_routes: Dict[int, List[Task]] = {} 
        best_reward = -INF                     

        for iteration in range(self.n_iterations): 
            solutions = []
            rewards = []

            for ant in range(self.n_ants): 
                routes = self._construct_ant_solution(shippers, orders) 
                reward = self._evaluate_routes(routes, shippers, orders) 
                solutions.append(routes)
                rewards.append(reward)

                if reward > best_reward: 
                    best_reward = reward
                    best_routes = routes

            for key in list(self.pheromone.keys()):
                self.pheromone[key] *= (1.0 - self.rho) 
                if self.pheromone[key] < self.tau_min:
                    self.pheromone[key] = self.tau_min 

            if best_reward > -INF and solutions:
                max_idx = rewards.index(max(rewards))
                iter_best_solution = solutions[max_idx]
                iter_best_reward = rewards[max_idx]

                deposit_val = self.Q * (1.0 + max(0.0, iter_best_reward) / 100.0)
                for sid, tasks in iter_best_solution.items():
                    shipper = next(s for s in shippers if s.id == sid)
                    curr_pos = shipper.position 
                    for task in tasks:
                        self._set_pheromone(curr_pos, task.pos, self._get_pheromone(curr_pos, task.pos) + deposit_val)
                        curr_pos = task.pos 

        return best_routes 

    def _decide_actions(self, obs: dict) -> Dict[int, Action]:
        shippers: List[Shipper] = obs["shippers"]
        orders: Dict[int, Order] = obs["orders"]

        new_orders_exist = len(obs.get("new_order_ids", [])) > 0
        any_shipper_done = any(sid not in self.current_plans or not self.current_plans[sid] for sid in range(self.env.C))

        if new_orders_exist or any_shipper_done:
            aco_plans = self._optimize_routes(obs)
            for sid in range(self.env.C):
                if sid in aco_plans:
                    self.current_plans[sid] = aco_plans[sid]
                else:
                    self.current_plans[sid] = []

        actions: Dict[int, Action] = {}

        for shipper in sorted(shippers, key=lambda s: s.id):
            sid = shipper.id
            plan = self.current_plans.get(sid, [])

            if not plan:
                actions[sid] = ("S", 0)
                continue

            next_task = plan[0] 
            goal = next_task.pos

            move = self._next_move(shipper.position, goal)
            next_position = valid_next_pos(shipper.position, move, self.grid)

            if next_position == goal:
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
