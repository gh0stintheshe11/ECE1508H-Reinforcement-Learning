# Avoid importing internal wrapper paths; use the stable gymnasium API instead
import numpy as np
from tqdm import trange
import gymnasium
import matplotlib.pyplot as plt
import pickle


class Agent():
    # define all parameters
    def __init__(self, n_states, n_actions, discount, lr, epsilon, env: gymnasium.Env):
        self.gamma = discount
        self.alpha = lr
        self.epsilon = epsilon
        self.n_states = n_states
        self.n_actions = n_actions
        self.env = env

        # initiate the action values by zeros
        ## self.Q = # COMPLETE
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)

    def epsGreedy(self, Q, s):
        '''
        s: current state
        '''
        # Implement epsilon greedy policy
        ## COMPLETE
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.n_actions)
        row = Q[s]
        best = np.flatnonzero(row == row.max())  # random tie-break
        return int(np.random.choice(best))

    # This is random walk
    # It has been completely implemented
    # You may use it as a reference for next parts 
    def RandWalk(self, n_episodes):
        
        # initiate a list to save average rewards collected
        reward_array = np.zeros(n_episodes)
        # agerage return up to time t
        R_avg = 0

        K = trange(n_episodes)
        
        # loop over episodes
        for k in K:
            
            # first reset environment
            self.env.reset()
            
            terminated = False
            while not terminated:
                # move randomly
                a = np.random.randint(self.n_actions)
                
                # interact with the environment
                _, reward, terminated, _, _ = self.env.step(a)
                if terminated:
                    # update processing bar
                    K.set_description(f'Episode {k+1} ended with reward {reward}')
                    K.refresh()
                    reward_array[k] = R_avg + (reward - R_avg) / (k+1)
                    break
        self.env.close()

        # plot learning curve
        plt.figure('Learning Curve')
        plt.plot([k+1 for k in range(n_episodes)],reward_array, color='black', linewidth=0.5)
        plt.ylabel('Average Reward', fontsize=12)
        plt.xlabel('Episode', fontsize=12)
        plt.title(f'Random Walk for {n_episodes} Episodes', fontsize=12)
        # plt.show()
        plt.savefig('assignment_2/random_walk.png')
        plt.close()
        
        return reward_array

    
    # Now, we have SARSA Algorithm
    def SARSA(self, n_episodes):
        '''
        n_episodes: number of episodes
        '''
        K = trange(n_episodes)
        
        # initiate a list to save average returns
        ## COMPLETE
        reward_list = []
        R_avg = 0.0

        # initiate Qfunction (by default by zero)
        Q = self.Q 

        for k in K:
            # initial state
            s, _ = self.env.reset()
          
            # initial action
            ## COMPLETE
            a = self.epsGreedy(Q, s)
            
            # define a flag for terminal state
            terminated = False # it is by default False

            # control loop
            while not terminated:

                # interact with the environment
                ## COMPLETE ## determine next state <s_next>, reward <reward>, and termination flag <terminated>
                s_next, reward, terminated, _, _ = self.env.step(a)

                # act by epsilon-greedy policy
                ## COMPLETE ## determine next action <a_next>
                a_next = self.epsGreedy(Q, s_next) if not terminated else 0
                
                # update action-values
                ## COMPLETE ## Update Q via SARSA approach
                td_target = reward + self.gamma * (0.0 if terminated else Q[s_next, a_next])
                Q[s, a] += self.alpha * (td_target - Q[s, a])
                
                if terminated:
                    K.set_description(f'Episode {k+1} ended')
                    K.refresh()
                    # Compute the average return up to this episode
                    ## COMPLETE ## save in a list
                    R_avg = R_avg + (reward - R_avg) / (k + 1)
                    reward_list.append(R_avg)
                    
                    # break out of the trajectory loop as we terminated
                    break
                
                # go for next state and action
                ## COMPLETE ##
                s, a = s_next, a_next
        self.env.close()
        
        self.Q = Q

        # plot learning curve
        plt.figure('Learning Curve')

        # Insert the list of average rewards in <reward_array>
        ## COMPLETE##
        reward_array = np.asarray(reward_list, dtype=np.float64)

        plt.plot([k+1 for k in range(n_episodes)],reward_array, color='black', linewidth=0.5)
        plt.ylabel('Average Reward', fontsize=12)
        plt.xlabel('Episode', fontsize=12)
        plt.title(f'Learning by SARSA for {n_episodes} Episodes', fontsize=12)
        # plt.show()
        plt.savefig('assignment_2/sarsa.png')
        plt.close()

        return Q, reward_array
    
    def QLearning(self, n_episodes):
        '''
        n_episodes: number of episodes
        '''
        K = trange(n_episodes)
        
        # initiate a list to save average returns
        ## COMPLETE
        reward_list = []
        R_avg = 0.0

        # initiate Qfunction (by default by zero)
        Q = self.Q

        for k in K:
            # initial state
            s, _ = self.env.reset()
               
            # define a flag for terminal state
            terminated = False # it is by default False

            # control loop
            while not terminated:

                # act by epsilon-greedy policy
                ## COMPLETE ## Compute action via epsilon-greedy policy
                a = self.epsGreedy(Q, s)
                
                
                # interact with the environment
                ## COMPLETE ## determine next state <s_next>, reward <reward>, and termination flag <terminated>
                s_next, reward, terminated, _, _ = self.env.step(a)

                # Q-learning update (only uses next state's max action)
                best_next = 0 if terminated else int(np.argmax(Q[s_next]))
                td_target = reward + self.gamma * (0.0 if terminated else Q[s_next, best_next])
                Q[s, a] += self.alpha * (td_target - Q[s, a])
                
                if terminated:
                    K.set_description(f'Episode {k+1} ended')
                    K.refresh()
                    # Compute the average return up to this episode
                    ## COMPLETE ## save in a list
                    R_avg = R_avg + (reward - R_avg) / (k + 1)
                    reward_list.append(R_avg)
                    
                    # break out of the trajectory loop as we terminated
                    break
                
                # go for next state
                ## COMPLETE ##
                s = s_next
        self.env.close()
        
        self.Q = Q

        # plot learning curve
        plt.figure('Learning Curve')

        # Insert the list of average rewards in <reward_array>
        ## COMPLETE##
        reward_array = np.asarray(reward_list, dtype=np.float64)

        plt.plot([k+1 for k in range(n_episodes)],reward_array, color='black', linewidth=0.5)
        plt.ylabel('Average Reward', fontsize=12)
        plt.xlabel('Episode', fontsize=12)
        plt.title(f'Learning by Q-Learning for {n_episodes} Episodes', fontsize=12)
        # plt.show()
        plt.savefig('assignment_2/q_learning.png')
        plt.close()
        
        return Q, reward_array
    

    # this method is to evaluate the trained agent
    # it is implemented completely
    # you may use it as a reference 
    def eval(self, n_episodes, Q = None):
        '''
        Q: trained Q-function
        n_episodes: number of episodes
        '''
        # optional to insert a manually computed Q
        if Q is not None:
            self.Q = Q

        K = trange(n_episodes)
        
        success_rate = 0
        
        for k in K:
            # initial state
            s, _ = self.env.reset()
            # initial action
            a = np.argmax(self.Q[s])
            
            terminated = False
            
            while not terminated:
                s_next, reward, terminated, _, _ = self.env.step(a)
                
                # act greedy using the Qfunction
                a_next = np.argmax(self.Q[s_next])
                
                if terminated:
                    K.set_description(f'Episode {k+1} ended with Reward {reward}')
                    K.refresh()
                    success_rate += reward
                    break
                s, a = s_next, a_next
        self.env.close()
        return success_rate
    


# this is to save Q-function of a trained agent
# it is completely implemented
def saveQ(agent:Agent, filename:str):
    with open(filename, 'wb') as outp:
        pickle.dump(agent.Q, outp, pickle.HIGHEST_PROTOCOL)


# this is to load already trained agent
# it is completely implemented
def loadAgent(n_states, n_actions, discount, lr, epsilon, env, filename:str):
    agent = Agent(n_states, n_actions, discount, lr, epsilon, env)
    with open(filename, 'rb') as inp:
        agent.Q = pickle.load(inp)
    return agent
