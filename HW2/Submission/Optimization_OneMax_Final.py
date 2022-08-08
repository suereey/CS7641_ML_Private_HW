#!/usr/bin/env python
# coding: utf-8

# In[1]:


import mlrose_hiive
from mlrose_hiive.fitness import OneMax
from mlrose_hiive.algorithms.decay import GeomDecay

import time
import matplotlib.pyplot as plt

import numpy as np


# In[42]:


def one_max(max_attempts = 50, max_iters = 50):
    

    print("The One max function is running")
   
    
    # fitness function
    fitness = mlrose_hiive.OneMax()
    problem = mlrose_hiive.DiscreteOpt(length=100, fitness_fn=fitness, maximize=True)
    
    
    # random hill climbing
    print("Start to run the RHC...")
    start = time.time()
    best_state_rhc, best_fitness_rhc, fitness_curve_rhc=  mlrose_hiive.random_hill_climb(                                   problem = problem, 
                                   max_attempts= max_attempts, 
                                   max_iters= max_iters,                                                                       
                                   curve= False,
                                   random_state=1, restarts = 0)
    end = time.time()
    runtime_rhc = end - start
    print("Done RHC with Runtime: ", runtime_rhc)
    print("RHC best fitness value: ", best_fitness_rhc)
    

    # simulataed annealing
    print("Start to run the SA...")
    start_time = time.time()
    best_state_sa, best_fitness_sa, fitness_curve_sa= mlrose_hiive.simulated_annealing(                                     problem = problem, 
                                     max_attempts=max_attempts,
                                     max_iters=max_iters, 
                                     init_state=None, 
                                     curve= False,
                                     random_state=1,
                                     schedule=GeomDecay(init_temp=100, decay=1, min_temp=0.1))
    
    end = time.time()
    runtime_sa = end - start
    print("Done SA with Runtime: ", runtime_sa)
    print("SA best fitness value: ", best_fitness_sa)

    # genetic algorithm
    print("Start to run the GA...")
    start_time = time.time()
    best_state_ga, best_fitness_ga, fitness_curve_ga = mlrose_hiive.genetic_alg(                             problem = problem, 
                             pop_size=10, 
                             mutation_prob=0.2, 
                             max_attempts=max_attempts, 
                             max_iters=max_iters, 
                             curve=False, 
                             random_state=1)
    end = time.time()
    runtime_ga = end-start
    print("Done GA with Runtime: ", runtime_ga)
    print("GA best fitness value: ", best_fitness_ga)

    
    # MIMIC
    #"""
    print("Start to run the MIMIC...")
    start_time = time.time()
    
    best_state_mimic, best_fitness_mimic, fitness_curve_mimic =     mlrose_hiive.mimic(                       problem = problem, 
                       pop_size= 10, 
                       keep_pct=0.2, 
                       max_attempts=max_attempts, 
                       max_iters=max_iters, 
                       curve=False, 
                       random_state=1)
    end = time.time()
    runtime_mimic = end-start
    print("Done MIMIC with Runtime: ", runtime_mimic)
    print("MIMIC best fitness value: ", best_fitness_mimic)
    
    
    return (best_fitness_rhc, runtime_rhc), (best_fitness_sa, runtime_sa), (best_fitness_ga, runtime_ga), (best_fitness_mimic, runtime_mimic)
    #"""
    #return best_fitness_rhc, best_fitness_sa, best_fitness_ga


# In[43]:


one_max()


# In[44]:


max_attempts_list = [1, 2, 5, 10]
max_iters_list = [1, 2, 5, 10]


# In[45]:


# value vs max attempts
attemp_tuple_list_rhc = []
attemp_tuple_list_sa = []
attemp_tuple_list_ga = []
attemp_tuple_list_mimic = []


time_attemp_tuple_list_rhc = []
time_attemp_tuple_list_sa = []
time_attemp_tuple_list_ga = []
time_attemp_tuple_list_mimic = []


for i_attempts in max_attempts_list:
    print("this is i ", i_attempts)
    a_list = []
    a_list = one_max(max_attempts = i_attempts, max_iters = 5)
    
    #print("a_list", a_list)
    
    rhc_best = a_list[0][0]
    attemp_tuple_list_rhc.append((i_attempts, rhc_best))
    rhc_time = a_list[0][1]
    time_attemp_tuple_list_rhc.append((i_attempts, rhc_time))
    
    sa_best = a_list[1][0]
    attemp_tuple_list_sa.append((i_attempts, sa_best))
    sa_time = a_list[1][1]
    time_attemp_tuple_list_sa.append((i_attempts, sa_time))
    
    ga_best = a_list[2][0]
    attemp_tuple_list_ga.append((i_attempts, ga_best))
    ga_time = a_list[2][1]
    time_attemp_tuple_list_ga.append((i_attempts, ga_time))
    
    mimic_best = a_list[3][0]
    attemp_tuple_list_mimic.append((i_attempts, mimic_best))
    mimic_time = a_list[3][1]
    time_attemp_tuple_list_mimic.append((i_attempts, mimic_time))
    print("finish this i")
    


# In[55]:


# plot value vs max attempts
plt.plot(*zip(*attemp_tuple_list_rhc), marker = 'o', markersize = 5, color='palegreen', label = "Random Hill Climbing")
plt.plot(*zip(*attemp_tuple_list_sa), marker = 'o', markersize = 5, color='steelblue', label = "Simulated Annealing")
plt.plot(*zip(*attemp_tuple_list_ga), marker = 'o', markersize = 5, color='darkred', label = "Genetic Algorithm")
plt.plot(*zip(*attemp_tuple_list_mimic), marker = 'o', markersize = 5, color='orange', label = "MIMIC")
plt.xlabel("Maximum attemps")
plt.ylabel("Best value")
plt.legend()
plt.ylim((40,80))
plt.show()
plt.close() 


# In[47]:


# plot time vs max attemps
plt.plot(*zip(*time_attemp_tuple_list_rhc), marker = "x", markersize = 5, color='palegreen', label = "Random Hill Climbing")
plt.plot(*zip(*time_attemp_tuple_list_sa), marker = "x", markersize = 5, color='steelblue', label = "Simulated Annealing")
plt.plot(*zip(*time_attemp_tuple_list_ga), marker = "x", markersize = 5, color='darkred', label = "Genetic Algorithm")
#plt.plot(*zip(*time_attemp_tuple_list_mimic), marker = "x", markersize = 5, color='orange', label = "MIMIC")
plt.xlabel("Maximum attemps")
plt.ylabel("Time")
plt.legend()
plt.show()
plt.close() 


# In[48]:


# plot time vs max attemps
#plt.plot(*zip(*time_attemp_tuple_list_rhc), marker = "x", markersize = 5, color='palegreen', label = "Random Hill Climbing")
#plt.plot(*zip(*time_attemp_tuple_list_sa), marker = "x", markersize = 5, color='steelblue', label = "Simulated Annealing")
#plt.plot(*zip(*time_attemp_tuple_list_ga), marker = "x", markersize = 5, color='darkred', label = "Genetic Algorithm")
plt.plot(*zip(*time_attemp_tuple_list_mimic), marker = "x", markersize = 5, color='orange', label = "MIMIC")
plt.xlabel("Maximum attemps")
plt.ylabel("Time")
plt.legend()
plt.show()
plt.close() 


# In[ ]:





# In[49]:


# maximum iteration
maxiters_tuple_list_rhc = []
maxiters_tuple_list_sa = []
maxiters_tuple_list_ga = []
maxiters_tuple_list_mimic = []

time_maxiters_tuple_list_rhc = []
time_maxiters_tuple_list_sa = []
time_maxiters_tuple_list_ga = []
time_maxiters_tuple_list_mimic = []

for i_maxiters in max_iters_list:
    print("this is i ", i_maxiters)
    a_list = []
    a_list = one_max(max_attempts = 5, max_iters = i_maxiters)
    
    rhc_best = a_list[0][0]
    maxiters_tuple_list_rhc.append((i_maxiters, rhc_best))
    rhc_time = a_list[0][1]
    time_maxiters_tuple_list_rhc.append((i_maxiters, rhc_time))
    print(rhc_best)
    print(rhc_time)
    sa_best = a_list[1][0]
    maxiters_tuple_list_sa.append((i_maxiters, sa_best))
    sa_time = a_list[1][1]
    time_maxiters_tuple_list_sa.append((i_maxiters, sa_time))
    
    ga_best = a_list[2][0]
    maxiters_tuple_list_ga.append((i_maxiters, ga_best))
    ga_time = a_list[2][1]
    time_maxiters_tuple_list_ga.append((i_maxiters, ga_time))
    
    mimic_best = a_list[3][0]
    maxiters_tuple_list_mimic.append((i_maxiters, mimic_best))
    mimic_time = a_list[3][1]
    time_maxiters_tuple_list_mimic.append((i_maxiters, mimic_time))
    


# In[57]:


# value vs iteration
plt.plot(*zip(*maxiters_tuple_list_rhc), marker = 'o', markersize = 5, color='palegreen', label = "Random Hill Climbing")
plt.plot(*zip(*maxiters_tuple_list_sa), marker = 'o', markersize = 5, color='steelblue', label = "Simulated Annealing")
plt.plot(*zip(*maxiters_tuple_list_ga), marker = 'o', markersize = 5, color='darkred', label = "Genetic Algorithm")
plt.plot(*zip(*maxiters_tuple_list_mimic), marker = 'o', markersize = 5, color='orange', label = "MIMIC")
plt.xlabel("Maximum iterations")
plt.ylabel("Best value")
plt.ylim((40, 80))
plt.legend()
plt.show()


# In[51]:


# time vs iteration
# value vs iteration
plt.plot(*zip(*time_maxiters_tuple_list_rhc), marker = 'o', markersize = 5, color='palegreen', label = "Random Hill Climbing")
plt.plot(*zip(*time_maxiters_tuple_list_sa), marker = 'o', markersize = 5, color='steelblue', label = "Simulated Annealing")
plt.plot(*zip(*time_maxiters_tuple_list_ga), marker = 'o', markersize = 5, color='darkred', label = "Genetic Algorithm")
#plt.plot(*zip(*time_maxiters_tuple_list_mimic), marker = 'o', markersize = 5, color='orange', label = "MIMIC")
plt.xlabel("Maximum iterations")
plt.ylabel("Time")
plt.legend()
plt.show()


# In[52]:


# time vs iteration
# value vs iteration
#plt.plot(*zip(*time_maxiters_tuple_list_rhc), marker = 'o', markersize = 5, color='palegreen', label = "Random Hill Climbing")
#plt.plot(*zip(*time_maxiters_tuple_list_sa), marker = 'o', markersize = 5, color='steelblue', label = "Simulated Annealing")
#plt.plot(*zip(*time_maxiters_tuple_list_ga), marker = 'o', markersize = 5, color='darkred', label = "Genetic Algorithm")
plt.plot(*zip(*time_maxiters_tuple_list_mimic), marker = 'o', markersize = 5, color='orange', label = "MIMIC")
plt.xlabel("Maximum iterations")
plt.ylabel("Time")
plt.legend()
plt.show()


# In[ ]:





# In[ ]:




