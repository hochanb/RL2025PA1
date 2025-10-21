import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import os
from env.gridworld_env import Action, TileType
from env.gridworld_mdp import GridWorldMDP

ARROWS = {
    Action.UP: '↑',
    Action.DOWN: '↓',
    Action.LEFT: '←',
    Action.RIGHT: '→'
}


def plot_value_and_policy(Q, policy, grid, iteration, width, height, policy_name, prefix='vi'):
    """Plot Q-values (action-value function) and policy arrows for each iteration.
    Each cell will be split diagonally into four parts, showing Q(s,a) for each action."""

    save_dir = os.path.join("outputs", f"{prefix}_{policy_name}")
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Define triangle coordinates for 4 actions: up, right, down, left
    triangles = {
        0: [(0, 0), (1, 0), (0.5, 0.5)],     # up
        1: [(1, 1), (0, 1), (0.5, 0.5)],     # down
        2: [(0, 1), (0, 0), (0.5, 0.5)],     # left
        3: [(1, 0), (1, 1), (0.5, 0.5)],     # right
    }

    # Plot Q-values per action per cell
    value_grid = np.full((height, width), np.nan)
    axes[0].imshow(np.ones((height, width)), cmap='gray', vmin=0, vmax=1)
    all_q_values = [q for Q_s in Q.values() for q in Q_s.values()]
    min_q_sa = min(all_q_values)
    max_q_sa = max(all_q_values)
    for (y, x), Q_s in Q.items():
        for a, q_value in Q_s.items():
            a = a.value
            tri = np.array(triangles[a]) + np.array([x - 0.5, y - 0.5])
            color = plt.cm.coolwarm((q_value - min_q_sa) / (max_q_sa - min_q_sa + 1e-8))
            poly = Polygon(tri, closed=True, facecolor=color)
            axes[0].add_patch(poly)
            mid = np.mean(tri, axis=0)
            axes[0].text(mid[0], mid[1], f"{q_value:.1f}", ha='center', va='center', fontsize=8, color='black')
    axes[0].set_title(f"Action-Value Function Q(s,a) - Iteration {iteration}")

    # Plot policy with arrows
    policy_grid = np.full((height, width), '', dtype=object)
    for (y, x), a in policy.items():
        policy_grid[y][x] = a

    axes[1].imshow(np.ones_like(value_grid), cmap='gray', vmin=0, vmax=1)
    for y in range(height):
        for x in range(width):
            if (y, x) in policy:
                arrow = ARROWS[policy[(y, x)]]
                axes[1].text(x, y, arrow, ha='center', va='center', fontsize=16)
            if grid[y][x] == TileType.WALL:
                axes[1].add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color='black'))
            elif grid[y][x] == TileType.TRAP:
                axes[1].add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color='red'))
            elif grid[y][x] == TileType.GOAL:
                axes[1].add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, color='green'))

    axes[1].set_title(f"Policy - Iteration {iteration}")

    for ax in axes:
        ax.set_xticks(np.arange(width))
        ax.set_yticks(np.arange(height))
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(False)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/iteration_{iteration}.png")
    plt.close()


#-----Policy Iteration-----#
def policy_evaluation(policy, mdp, gamma=0.95, theta=1e-3):
    Q_s = {a: 0 for a in mdp.actions}
    Q = {s: Q_s.copy() for s in mdp.states} # initial value as zero
    while True:
        delta = 0
        for s in mdp.states:
            for a in mdp.actions:
                next_s, reward, done = mdp.get_transition(s, a)
                next_a = policy[next_s]
                next_q = Q[next_s][next_a]
                Q_new = reward + gamma * next_q * (not done) # Bellman Equation, deterministic env
                delta = max(delta, abs(Q[s][a] - Q_new))
                Q[s][a] = Q_new

        if delta < theta:
            break
    return Q

def policy_improvement(Q, mdp, gamma=0.95):
    policy_stable = True
    policy = {}
    for s in mdp.states:
        old_action = policy.get(s) 
        # get q(s,a) for all actions possible for the current state
        action_values = Q[s]


        best_action = max(action_values, key=action_values.get) # search max q 
        policy[s] = best_action # select action with highest q and update policy

        # if updated, not converged
        if old_action is not None and old_action != best_action:
            policy_stable = False

    return policy, policy_stable

def policy_iteration(mdp, policy_name, gamma=0.95, theta=1e-03, max_iterations=80):
    # # uncomment if you want to set initial policy as random movement
    # policy = {s: random.choice(mdp.actions) for s in mdp.states} 
    # set initial policy as moving right, for faster convergence.
    policy = {s: Action.RIGHT for s in mdp.states} 
    iteration = 0
    policy_changes = []

    while iteration < max_iterations:
        # value function on current policy
        Q = policy_evaluation(policy, mdp, gamma, theta) 
                
        old_policy = policy.copy()
        # compute policy improvement based on current value function
        policy, _ = policy_improvement(Q, mdp, gamma) 

        # measure how much policy has changed for each state
        changed = sum(old_policy[s] != policy[s] for s in mdp.states) 
        policy_changes.append(changed)

        plot_value_and_policy(Q, policy, mdp.env.grid, iteration, mdp.width, mdp.height, policy_name, prefix='pi')
        print(f"[PI Iter {iteration}] policy changes: {changed}")

        # check convergence
        if changed == 0:
            break

        iteration += 1

    return Q, policy




#-----Value Iteration-----#
def value_iteration(mdp, policy_name, gamma=0.95, theta=1e-3, max_iterations=80):
    Q_s = {a: 0 for a in mdp.actions}
    Q = {s: Q_s.copy() for s in mdp.states} # initial value as zero

    policy = {s: Action.UP for s in mdp.states} # set moving up as initial policy
    iteration = 0
    deltas = []

    while iteration < max_iterations:
        delta = 0
        new_Q = {s: Q_s.copy() for s in mdp.states} # deep copy

        for s in mdp.states:
            max_value = float('-inf')
            best_action = None

            # compute q(s,a) for all actions possible for the current state
            for a in mdp.actions:
                next_s, reward, done = mdp.get_transition(s, a) # deterministic env, only one next_s
                max_next_q = max(Q[next_s].values())    # synchronous update
                q_value = reward + gamma * (0 if done else max_next_q) # Bellman equation
                
                # update Q-value
                new_Q[s][a] = q_value
                delta = max(delta, abs(Q[s][a] - new_Q[s][a])) # how much v decreased
                # print(f"Q[{s}][{a}] updated from {Q[s][a]:.3f} to {new_Q[s][a]:.3f}")

                # select action with highest q value
                if q_value > max_value:
                    max_value = q_value
                    best_action = a

            # update policy
            policy[s] = best_action

        Q = new_Q

        deltas.append(delta)
        plot_value_and_policy(Q, policy, mdp.env.grid, iteration, mdp.width, mdp.height, policy_name, prefix='vi')

        print(f"[VI Iter {iteration}] max Δ: {delta:.5f}")

        # if delta is smaller than theta, then converged
        if delta < theta:
            break

        iteration += 1

    return Q, policy



