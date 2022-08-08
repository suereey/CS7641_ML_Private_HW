#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import time
from tqdm import tqdm


# In[2]:


import gym
import hiive.mdptoolbox
import hiive.mdptoolbox.mdp
import hiive.mdptoolbox.example

from gym.envs.toy_text.frozen_lake import generate_random_map
import openai


# ## Generate frozen lake q learning

# In[3]:


value_size = 20


# In[4]:


def qlearning(aString, gamma_array):
    if aString == "small":
        environment = 'FrozenLake-v1'
        env = gym.make(environment)
        env = env.unwrapped
        plot_data = performflQl(env, gamma_array)
        print(plot_data)
        # raise KeyError
    else:    
        environment = 'FrozenLake-v1'
        random_map = generate_random_map(size=value_size, p=0.8)
        env = gym.make(environment, desc=random_map)
        env = env.unwrapped
        plot_data = performflQl(env, gamma_array)
    return plot_data


# In[8]:


def performflQl(env, gamma_array):
    print('Q LEARNING FOR FROZEN LAKE')
    start = time.time()
    rewards_list = []
    iterations_list = []
    time_array = []

    np.random.seed(500)

    for gamma in gamma_array:
        print("running gamma = ", gamma)
        Q = np.zeros((env.observation_space.n, env.action_space.n))
        rewards = []
        iters = []
        alpha = 0.1
        
        episodes = int(10000 * 40 * value_size**2 / 11**2)
        epsilon = 0

        for episode in tqdm(range(episodes)):
            state = env.reset()
            complete = False
            total_reward = 0
            max_steps = 1000000
            for i in range(max_steps):
                if complete:
                    break
                current = state
                if np.random.rand() < epsilon:
                    action = np.argmax(Q[current, :])
                else:
                    action = env.action_space.sample()
                state, reward, complete, info = env.step(action)
                if reward != 0:
                    print("non zero reward",  i, state, reward, complete, info, "current episode", episode)
                total_reward += reward
                Q[current, action] += alpha * (reward + gamma * np.max(Q[state, :]) - Q[current, action])
            epsilon = min(0.95, 1 - np.exp(-epsilon / 10000 / (value_size**2 / 10**2)) )

            if Q.max() == 0:
                epsilon = 0
            rewards.append(total_reward)
            iters.append(i)


        rewards_list.append(np.mean(rewards))
        iterations_list.append(np.mean(iters))
        end = time.time()
        time_array.append(end - start)

    env.close()

    stats  = {
        "rewards": rewards_list,
        "iterations": iterations_list,
        "time" : time_array
    }
    return stats


# In[9]:


gamma_array = [0.0001, 0.1, 0.5, 0.9, 0.9999]


# In[10]:


plot_data_small = qlearning("small", gamma_array)
plot_data_large = qlearning("large", gamma_array)


# In[15]:


# q learining, gamma vs iteration
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_array, plot_data_small["iterations"], label='16 states')
plt.plot(gamma_array, plot_data_large["iterations"], label='2500 states')
plt.xlabel('Gamma')
plt.ylabel('Numbers of Iterations to Coverge')
plt.title('Q Learning: Iterations vs Gamma')
plt.ylim(0, 8)
plt.legend()
plt.show()
plt.clf()


# In[12]:


# q learining, gamma vs time
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_array, plot_data_small["time"], label='16 states')
plt.plot(gamma_array, plot_data_large["time"], label='2500 states')
plt.xlabel('Gamma')
plt.ylabel('Times to Coverge')
plt.title('Q Learning: Times vs Gamma')
plt.legend()
plt.show()
plt.clf()


# In[14]:


# q learining, gamma vs reward
plt.style.use('seaborn-whitegrid')
plt.plot(gamma_array, plot_data_small["rewards"], label='16 states')
plt.plot(gamma_array, plot_data_large["rewards"], label='2500 states')
# plt.plot(plot_data_large["rewards"], label='2500 states')
plt.xlabel('Gamma')
plt.ylabel('Rewards Coverge')
plt.title('Q Learning: Rewards vs Gamma')
plt.legend()
plt.show()
plt.clf()


# 
