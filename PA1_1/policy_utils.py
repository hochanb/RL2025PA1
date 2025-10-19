import numpy as np
import random

# policy utils
# policy: {state: [action_probabilities]}
def create_default_greedy_policy(mdp, default_action=0):
    default_policy = [0] * len(mdp.actions)
    default_policy[default_action] = 1.0
    policy = {s: default_policy.copy() for s in mdp.states}
    return policy

def create_random_greedy_policy(mdp):
    policy = {}
    for s in mdp.states:
        action_probs = [0] * len(mdp.actions)
        random_action = random.choice(mdp.actions)
        action_probs[random_action.value] = 1.0
        policy[s] = action_probs
    return policy

def create_uniform_random_policy(mdp):
    num_actions = len(mdp.actions)
    action_probs = [1.0 / num_actions] * num_actions
    policy = {s: action_probs.copy() for s in mdp.states}
    return policy

def create_random_distribution_policy(mdp):
    policy = {}
    for s in mdp.states:
        action_probs = np.random.rand(len(mdp.actions))
        action_probs /= action_probs.sum()  # normalize to sum to 1
        policy[s] = action_probs.tolist()
    return policy

def greedy_distribution(greedy_action, mdp):
    action_probs = [0] * len(mdp.actions)
    action_probs[greedy_action] = 1.0
    return action_probs

def eps_soft_distribution(best_action, mdp, epsilon=0.1):
    action_probs = [epsilon / len(mdp.actions)] * len(mdp.actions)
    action_probs[best_action] += (1.0 - epsilon) 
    return action_probs

def sample_action_from_policy(policy, state):
    action_probs = policy[state]
    return np.random.choice(len(action_probs), p=action_probs)

def best_action_from_policy(policy, state):
    action_probs = policy[state]
    return int(np.argmax(action_probs))

def copy_policy(policy):
    new_policy = {}
    for s, action_probs in policy.items():
        new_policy[s] = action_probs.copy()
    return new_policy

def compare_policies(policy1, policy2):
    changed = 0
    for s in policy1.keys():
        if not np.allclose(policy1[s], policy2[s], atol=1e-5):
            changed += 1
    return changed