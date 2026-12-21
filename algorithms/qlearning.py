"""Q-learning (part D): learning to act without the model, for any Environment."""
import random
from typing import Optional

from core.environment import A, Environment, S
from core.mdp import MDP
from core.qtable import QTable


def epsilon_greedy(q: QTable[S, A], state: S, actions: list[A], epsilon: float) -> A:
    """With probability epsilon, an action chosen uniformly at random (exploration); otherwise
    the greedy action, q.best_action (exploitation)."""
    # TODO: as in the lab.
    if random.random() < epsilon:
        return random.choice(actions)
    else:
        return q.best_action(state, actions)

def q_learning(env: Environment[S, A], episodes: int, alpha: float, gamma: float, epsilon: float,
               q: Optional[QTable[S, A]] = None, history: Optional[list[float]] = None,
               max_steps: int = 1000) -> QTable[S, A]:
    """Learn Q-values by trial and error, for the given number of episodes, choosing the actions
    with epsilon_greedy. After each step (s, a, r, s'), update

        Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))

    where the target is r if the episode is over, and r + gamma * max over a' of Q(s', a')
    otherwise.

    q: the table to learn in (for example QTable(initial=1.0)), which is updated and returned;
    by default, a new table with all values at 0. history: if given, the total reward of each
    episode is appended to it. An episode ends when the environment says so, or after max_steps
    steps."""
    # TODO: as in the lab (the signature is the same).
    if q is None:
        q = QTable[S, A]()

    for _ in range(episodes):
        state,done,step,total_reward = env.reset(), False,0, 0.0
        while not done and step < max_steps:
            actions =epsilon_greedy(q, state, env.actions(state), epsilon)
            next_state, reward, done = env.step(state, actions)
            total_reward += reward
            step += 1
            if done:    
                target = reward
            else:
               target = reward + gamma*q.best_value(next_state,env.actions(next_state))
            old= q.get(state, actions)
            q.set(state, actions, old + alpha * (target - old))
            state = next_state 
        if history is not None:
            history.append(total_reward) 
    return q

def learned_policy(mdp: MDP[S, A], q: QTable[S, A]) -> dict[S, A]:
    """Given: the greedy policy of q, for every state of mdp that is not terminal: the action with
    the largest Q-value (if several, the first in the order of mdp.actions). In the states that
    learning never visited, all the Q-values are equal, so this is the first action."""
    return {s: max(mdp.actions(s), key=lambda a: q.get(s, a)) for s in mdp.states() if not mdp.is_terminal(s)}
