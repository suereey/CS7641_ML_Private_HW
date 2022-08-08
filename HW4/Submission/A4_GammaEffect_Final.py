#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import time


# In[2]:


import gym
import hiive.mdptoolbox
import hiive.mdptoolbox.mdp
import hiive.mdptoolbox.example

from gym.envs.toy_text.frozen_lake import generate_random_map
import openai


# ## generate frozenlake state space

# In[4]:


def performFrozenLakeExperiment_small():
    openai_int = openai.OpenAI_MDPToolbox('FrozenLake-v1', True)
    states_small = openai_int.P
    rewards_small = openai_int.R
    return states_small, rewards_small

def performFrozenLakeExperiment_large():
    random_map = generate_random_map(size=30, p=0.8)
    openai_int_big = openai.OpenAI_MDPToolbox('FrozenLake-v1', True, desc=random_map)
    states_large = openai_int_big.P
    rewards_large = openai_int_big.R
    
    return states_large, rewards_large


# In[38]:


def value_iter_gamma(aString, gamma_list):
    print("Start running Frozen Lake value iteration, GAMMA")

    if aString == "small":
        states, rewards = performFrozenLakeExperiment_small()
    else:
        states, rewards = performFrozenLakeExperiment_large()
    
    iteration_list = []
    avg_error_list = []
    avg_reward_list = []
    time_itr_list= []
    value_list = []
    for i in gamma_list:
        vi = hiive.mdptoolbox.mdp.ValueIteration(states, rewards, i, epsilon=0.01)
        vi_stats = vi.run()
        
        iteration_list.append(vi_stats[-1]["Iteration"])
        avg_error_list.append(vi_stats[-1]["Error"])
        avg_reward_list.append(vi_stats[-1]["Reward"])
        time_itr_list.append(vi_stats[-1]["Time"])

    return iteration_list, avg_error_list, avg_reward_list, time_itr_list
     


# ## Value iteration gamma

# In[39]:


gamma_list = []
gamma = 0.01
while gamma < 1:
    gamma_list.append(gamma)
    gamma +=0.01
    


# In[40]:


small_iteration_list, small_avg_error_list, small_avg_reward_list, small_time_itr_list = value_iter_gamma("small", gamma_list)
large_iteration_list, large_avg_error_list, large_avg_reward_list, large_time_itr_list = value_iter_gamma("large", gamma_list)


# In[41]:


#value iteration, GAMMA, iterations to reach converge
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, small_iteration_list, label='16 states')
plt.plot(gamma_list, large_iteration_list, label='2500 states')
plt.title('Value Iteration: Numbers of Iterations to Convergence vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Numbers of Iterations to Convergence')
plt.legend()
plt.show()
plt.clf()


# In[42]:


#value iteration, GAMMA, final error
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, small_avg_error_list, label='16 states')
plt.plot(gamma_list, large_avg_error_list, label='2500 states')
plt.title('Value Iteration: Error vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Error')
plt.legend()
plt.show()
plt.clf()


# In[74]:


#value iteration, GAMMA, final reward
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, small_avg_reward_list, label='16 states')
plt.plot(gamma_list, large_avg_reward_list, label='2500 states')
plt.title('Value Iteration: Reward vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Reward')
plt.ylim(0.3,1)
plt.legend()
plt.show()
plt.clf()

print("Value iteration reward for 16 grids gamma = 0.99 is: ", small_avg_reward_list[-1])
print("Value iteration reward for 2500 grids gamma = 0.99 is: ", large_avg_reward_list[-1])


# In[69]:


#value iteration, GAMMA, time consumption
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, small_time_itr_list, label='16 states')
plt.plot(gamma_list, large_time_itr_list, label='2500 states')
plt.title('Value Iteration: Time vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Time')
plt.legend()
plt.show()
plt.clf()


# ## policy iteration, gamma

# In[61]:


def policy_iter_gamma(aString, gamma_list):
    print("Start running Frozen Lake policy iteration, GAMMA")

    if aString == "small":
        states, rewards = performFrozenLakeExperiment_small()
    else:
        states, rewards = performFrozenLakeExperiment_large()
    
    iteration_list = []
    avg_error_list = []
    avg_reward_list = []
    time_itr_list= []
    value_list = []
    for i in gamma_list:
        pi = hiive.mdptoolbox.mdp.PolicyIteration(states, rewards, i)
        pi_stats = pi.run()
        
        iteration_list.append(pi_stats[-1]["Iteration"])
        avg_error_list.append(pi_stats[-1]["Error"])
        avg_reward_list.append(pi_stats[-1]["Reward"])
        time_itr_list.append(pi_stats[-1]["Time"])
    print(iteration_list)
    return iteration_list, avg_error_list, avg_reward_list, time_itr_list
     


# In[64]:


p_small_iteration_list, p_small_avg_error_list, p_small_avg_reward_list, p_small_time_itr_list = policy_iter_gamma("small", gamma_list)
p_large_iteration_list, p_large_avg_error_list, p_large_avg_reward_list, p_large_time_itr_list = policy_iter_gamma("large", gamma_list)


# In[65]:


#policy iteration, GAMMA, iterations to reach converge
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, p_small_iteration_list, label='16 states')
plt.plot(gamma_list, p_large_iteration_list, label='2500 states')
plt.title('Policy Iteration: Numbers of Iterations to Convergence vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Numbers of Iterations to Convergence')
plt.legend()
plt.show()
plt.clf()


# In[75]:


#Policy iteration, GAMMA, reward
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, p_small_avg_reward_list, label='16 states')
plt.plot(gamma_list, p_large_avg_reward_list, label='2500 states')
plt.title('Policy Iteration: Reward vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Reward')
plt.ylim(0.3,1)
plt.legend()
plt.show()
plt.clf()


print("Policy iteration reward for 16 grids gamma = 0.99 is: ", p_small_avg_reward_list[-1])
print("Policy iteration reward for 2500 grids gamma = 0.99 is: ", p_large_avg_reward_list[-1])


# In[68]:


#Policy iteration, GAMMA, time consumption
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, p_small_time_itr_list, label='16 states')
plt.plot(gamma_list, p_large_time_itr_list, label='2500 states')
plt.title('Policy Iteration: Time vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Time')
plt.legend()
plt.show()
plt.clf()


# ## Stabilize gamma

# In[83]:


gamma_list = []

gamma = 0.99
gap = (1-gamma)/1000
while gamma < 1:
    gamma_list.append(gamma)
    gamma += gap


# In[84]:


small_iteration_list, small_avg_error_list, small_avg_reward_list, small_time_itr_list = value_iter_gamma("small", gamma_list)
large_iteration_list, large_avg_error_list, large_avg_reward_list, large_time_itr_list = value_iter_gamma("large", gamma_list)


# In[87]:


#value iteration, GAMMA, final reward
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, small_avg_reward_list, label='16 states')
plt.plot(gamma_list, large_avg_reward_list, label='2500 states')
plt.title('Value Iteration: Reward vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Reward')
plt.ylim(0.8,1)
plt.legend()
plt.show()
plt.clf()

print("Value iteration reward for 16 grids gamma = ", gamma_list[-1], " is: ", small_avg_reward_list[-1])
print("Value iteration reward for 2500 grids gamma = ", gamma_list[-1], " is: ", large_avg_reward_list[-1])


# In[86]:


p_small_iteration_list, p_small_avg_error_list, p_small_avg_reward_list, p_small_time_itr_list = policy_iter_gamma("small", gamma_list)
p_large_iteration_list, p_large_avg_error_list, p_large_avg_reward_list, p_large_time_itr_list = policy_iter_gamma("large", gamma_list)


# In[ ]:


#Policy iteration, GAMMA, reward
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_list, p_small_avg_reward_list, label='16 states')
plt.plot(gamma_list, p_large_avg_reward_list, label='2500 states')
plt.title('Policy Iteration: Reward vs Gamma')
plt.xlabel('Gamma')
plt.ylabel('Reward')
plt.ylim(0.8,1)
plt.legend()
plt.show()
plt.clf()


print("Policy iteration reward for 16 grids gamma = ", gamma_list[-1], " is: ", p_small_avg_reward_list[-1])
print("Policy iteration reward for 2500 grids gamma = ", gamma_list[-1], " is: ", p_large_avg_reward_list[-1])


# In[ ]:




