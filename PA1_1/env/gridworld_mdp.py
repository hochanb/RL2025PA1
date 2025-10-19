# env/gridworld_mdp.py

from env.gridworld_env import TileType, Action
import random

class GridWorldMDP:
    def __init__(self, env, stochasticity=0.0):
        self.env = env
        self.height = env.height
        self.width = env.width
        self.actions = list(Action)

        # define all tiles as states (if the tile is not a wall)
        self.states = [(y, x) for y in range(self.height) for x in range(self.width)
                       if env.grid[y][x] != TileType.WALL]
        # print(self.states)


    # state transtion: (state, action) → (next_state, reward, done)
    # deterministic transition
    def get_transition(self, state, action):
        y, x = state
        move = {
            Action.UP: (-1, 0),
            Action.DOWN: (1, 0),
            Action.LEFT: (0, -1),
            Action.RIGHT: (0, 1)
        }[action]

        new_y, new_x = y + move[0], x + move[1]
        
        # if the next position is outside the map
        if not (0 <= new_y < self.height and 0 <= new_x < self.width):
            return state, -1, False

        tile = self.env.grid[new_y][new_x]
        if tile == TileType.WALL:
            return state, -1, False
        elif tile == TileType.TRAP:
            return (new_y, new_x), -100, True
        elif tile == TileType.GOAL:
            return (new_y, new_x), 100, True
        else:
            return (new_y, new_x), -1, False
        
    def get_transition_stochastic(self, state, action):
        if random.random() < self.env.stochasticity:
            action = random.choice([a for a in self.actions if a != action])
        return self.get_transition(state, action)
        
    def get_all_transitions(self, state, action):
        """
        Returns a list of (probability, next_state, reward, done) tuples
        for all possible outcomes of taking action in state.
        """
        transitions = [] # (probability, next_state, reward, done)
        next_state, reward, done = self.get_transition(state, action)
        transitions.append((1 - self.env.stochasticity, next_state, reward, done))

        if self.env.stochasticity > 0:
            other_actions = [a for a in self.actions if a != action]
            prob = self.env.stochasticity / len(other_actions)
            for other_action in other_actions:
                next_state, reward, done = self.get_transition(state, other_action)
                transitions.append((prob, next_state, reward, done))

        return transitions