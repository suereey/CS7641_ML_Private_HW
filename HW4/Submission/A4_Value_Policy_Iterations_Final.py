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


# In[3]:


def performFrozenLakeExperiment_small():
    openai_int = openai.OpenAI_MDPToolbox('FrozenLake-v1', True)
    states_small = openai_int.P
    rewards_small = openai_int.R
    return states_small, rewards_small

def performFrozenLakeExperiment_large():
    random_map = generate_random_map(size=50, p=0.8)
    openai_int_big = openai.OpenAI_MDPToolbox('FrozenLake-v1', True, desc=random_map)
    states_large = openai_int_big.P
    rewards_large = openai_int_big.R
    
    return states_large, rewards_large


# ## Value Iteraion

# In[16]:


def value_iter(aString):
    print("Start running Frozen Lake value iteration, iteration")
    if aString == "small":
        states, rewards = performFrozenLakeExperiment_small()
    else:
        states, rewards = performFrozenLakeExperiment_large()
    
    
    iteration_list = []
    avg_error_list = []
    avg_reward_list = []
    time_itr_list = []

    
    vi = hiive.mdptoolbox.mdp.ValueIteration(states, rewards, gamma = 0.99, epsilon=0.001)
    vi_stats = vi.run()
    
    for each_dict in vi_stats:
        iteration_list.append(each_dict["Iteration"])
        avg_error_list.append(each_dict["Error"])
        avg_reward_list.append(each_dict["Reward"])
        time_itr_list.append(each_dict["Time"])
    #print(aString)
    #print(iteration_list)
    return iteration_list, avg_error_list, avg_reward_list, time_itr_list


# In[17]:


small_iteration_list, small_avg_error_list, small_avg_reward_list, small_time_itr_list = value_iter("small")
large_iteration_list, large_avg_error_list, large_avg_reward_list, large_time_itr_list = value_iter("large")


# In[18]:


# Plot reward vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(small_iteration_list, small_avg_reward_list, label='16 states')
plt.plot(large_iteration_list, large_avg_reward_list, label='2500 states')
plt.title('Value iteration: Reward vs Iteration')
plt.xlabel('Iterations')
plt.ylabel('Reward')
plt.ylim((0.3, 1))
plt.legend()
plt.show()
plt.savefig("Value Iteration: Reward vs iterations")
plt.clf()


# In[19]:


# Plot error vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(small_iteration_list, small_avg_error_list, label='16 states')
plt.plot(large_iteration_list, large_avg_error_list, label='2500 states')
plt.title('Value iteration: Reward vs Iteration')
plt.xlabel('Iterations')
plt.ylabel('Error')
plt.ylim((0,0.4))
plt.legend()
plt.savefig("Value Iteration: Error vs iterations")
plt.show()
plt.clf()


# In[20]:


# Plot Time vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(small_iteration_list, small_time_itr_list, label='16 states')
plt.plot(large_iteration_list, large_time_itr_list, label='2500 states')
plt.title('Value iteration: Time vs Iteration')
plt.xlabel('Iterations')
plt.ylabel('Time consumption')
plt.savefig("Value Iteration: Time vs iterations")
plt.legend()
plt.show()
plt.clf()


# In[1]:


## Policy Iteration


# In[27]:


def policy_iter(aString):
    print("Start running Frozen Lake policy iteration, iteration")
    if aString == "small":
        states, rewards = performFrozenLakeExperiment_small()
    else:
        states, rewards = performFrozenLakeExperiment_large()
    
    iteration_list = []
    avg_error_list = []
    avg_reward_list = []
    time_itr_list = []

    vi = hiive.mdptoolbox.mdp.PolicyIteration(states, rewards, gamma = 0.99)
    vi_stats = vi.run()
    
    for each_dict in vi_stats:
        iteration_list.append(each_dict["Iteration"])
        avg_error_list.append(each_dict["Error"])
        avg_reward_list.append(each_dict["Reward"])
        time_itr_list.append(each_dict["Time"])
    #print(aString)
    #print(iteration_list)
    return iteration_list, avg_error_list, avg_reward_list, time_itr_list


# In[28]:


p_small_iteration_list, p_small_avg_error_list, p_small_avg_reward_list, p_small_time_itr_list = policy_iter("small")
p_large_iteration_list, p_large_avg_error_list, p_large_avg_reward_list, p_large_time_itr_list = policy_iter("large")


# In[29]:


# Plot reward vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(p_small_iteration_list, p_small_avg_reward_list, label='16 states')
plt.plot(p_large_iteration_list, p_large_avg_reward_list, label='2500 states')
plt.title('Policy iteration: Reward vs Iteration')
plt.xlabel('Iterations')
plt.ylabel('Reward')
plt.xlim(0,20)
plt.ylim((0.3, 1))
plt.legend()
plt.show()
plt.savefig("Policy iteration: Reward vs iterations")
plt.clf()


# In[30]:


# Plot error vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(p_small_iteration_list, p_small_avg_error_list, label='16 states')
plt.plot(p_large_iteration_list, p_large_avg_error_list, label='2500 states')
plt.title('Policy iteration: Reward vs Iteration')
plt.xlabel('Iterations')
plt.ylabel('Error')
plt.xlim(0,20)
plt.ylim((-0.1,0.2))
plt.legend()
plt.savefig("Policy Iteration: Error vs iterations")
plt.show()
plt.clf()


# In[31]:


# Plot Time vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(p_small_iteration_list,p_small_time_itr_list, label='16 states')
plt.plot(p_large_iteration_list, p_large_time_itr_list, label='2500 states')
plt.title('Policy iteration: Time vs Iteration')
plt.xlabel('Iterations')
plt.xlim(0,10)
plt.ylim(-0.5,3)
plt.ylabel('Time consumption')
plt.savefig("Policy Iteration: Time vs iterations")
plt.legend()
plt.show()
plt.clf()
