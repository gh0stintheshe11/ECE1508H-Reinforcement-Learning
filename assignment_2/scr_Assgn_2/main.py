import gymnasium as gym
import numpy as np

# Load from what you have implemented
from Agent import Agent, saveQ, loadAgent


## define MAP for frozen lake
MAP = ["SFFF", "FHFH", "FFFH", "HFFG"]

## load the environment
env = gym.make("FrozenLake-v1", desc=MAP, map_name="4x4", is_slippery=False)

## take a look at the environment
n_states, n_actions = env.observation_space.n, env.action_space.n
print(f"{n_states} states")
print(f"{n_actions} actions")

## Set the parameters
gamma = 0.9
alpha = 0.1
epsilon = 0.3


### UNCOMMENT EACH SECTION THAT YOU NEED

## load your implemented Agent
agent = Agent(n_states, n_actions, discount=gamma, lr=alpha, epsilon=epsilon, env=env)

## set the number of episodes
n_episodes = 1000

# ## apply Random Walk
# agent.RandWalk(n_episodes)


## train using SARSA
agent.SARSA(n_episodes)
# save the Qfunction
saveQ(agent, "assignment_2/sarsa.pkl")

## train by Q-Learning
agent.QLearning(n_episodes)
# save the Qfunction
saveQ(agent, "assignment_2/q_learning.pkl")


## evaluated sarsa
n_test = 100  # number of testing episodes
# load already trained agent
agent = loadAgent(n_states, n_actions, discount=gamma, lr=alpha, epsilon=epsilon, env=env, filename="assignment_2/sarsa.pkl")
# evaluate it
success_rate = agent.eval(n_test)
print(f"Success rate: {success_rate}/{n_test} = {success_rate / n_test * 100:.2f}%")

## evaluated q-learning
n_test = 100  # number of testing episodes
# load already trained agent
agent = loadAgent(n_states, n_actions, discount=gamma, lr=alpha, epsilon=epsilon, env=env, filename="assignment_2/q_learning.pkl")
# evaluate it
success_rate = agent.eval(n_test)
print(f"Success rate: {success_rate}/{n_test} = {success_rate / n_test * 100:.2f}%")
