#!/usr/bin/env python
# coding: utf-8

# In[1]:


import mlrose_hiive
from mlrose_hiive.algorithms import random_hill_climb 
from mlrose_hiive.opt_probs import DiscreteOpt
from mlrose_hiive.fitness import FourPeaks  


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn import datasets
import matplotlib.pyplot as plt
from sklearn import tree
import time
from sklearn.model_selection import ShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
import seaborn as sns


# In[23]:


data = pd.read_csv("winequality-red.csv", sep = ";")
data.head()
sns.countplot(data["quality"]).set(title='Count number of wines in different quanlity')

# preprocessing
# 1. seperate the quality into 2 bins
bins = (2, 6.5, 8)
group_names = ["bad", "good"]
data["quality"] = pd.cut(data["quality"], bins = bins, labels = group_names)
data["quality"].unique()


label_quality = LabelEncoder()
data["quality"] = label_quality.fit_transform(data["quality"])
data.head(10)

data["quality"].value_counts()
# High quality: 217
sns.countplot(data["quality"]).set(title='Count number of wines in different quanlity')


X = data.drop("quality", axis = 1)
y = data["quality"]
y = y.to_numpy()

print("type of y", type(y))


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.1)


# In[4]:


start_time = time.time()
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)

dt_model =DecisionTreeClassifier(max_features = "log2", criterion='entropy',ccp_alpha=0.0025)
dt_model.fit(X_train, y_train)

predictions = dt_model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print("Run time: --- %s seconds ---" % (time.time() - start_time))
print("entropy acc", acc)


# In[ ]:





# ## Loss curve plot

# In[5]:


# loss function, numbers of iteration vs loss

print("Running Loss function for neural network")



print("Running backpropagation")
loss_list_nn = []
for i in range(1, 3000, 100):
    clf_nn = mlrose_hiive.NeuralNetwork(hidden_nodes = [3,2], algorithm = 'gradient_descent', 
                                        bias = True, 
                                        learning_rate = 0.1, 
                                        max_attempts = 1000, 
                                        max_iters = i)
    clf_nn.fit(X_train, y_train)
    y_pred = clf_nn.predict(X_test)
    loss_list_nn.append((i, clf_nn.loss))

print("Running ranodm hill climbing")
loss_list_rh = []
for i in range(1, 3000, 100):
    clf_rh = mlrose_hiive.NeuralNetwork(hidden_nodes = [3,2], algorithm = 'random_hill_climb',
                                        bias = True, 
                                        learning_rate = 0.1, 
                                        max_attempts = 1000, 
                                        max_iters = i)
    clf_rh.fit(X_train, y_train)
    y_pred = clf_rh.predict(X_test)
    loss_list_rh.append((i, clf_rh.loss))


print("Running ranodm simulated annealing")
loss_list_sa = []
for i in range(1, 3000, 100):
    clf_sa = mlrose_hiive.NeuralNetwork(hidden_nodes = [3,2], algorithm = 'simulated_annealing',
                                        bias = True, 
                                        learning_rate = 0.1, 
                                        max_attempts = 1000, 
                                        max_iters = i)
    clf_sa.fit(X_train, y_train)
    y_pred = clf_sa.predict(X_test)
    loss_list_sa.append((i, clf_sa.loss))
#"""
print("Running ranodm genetic algorithm")
loss_list_ga = []
for i in range(1, 3000, 100):
    #print("this is ga i", i)
    clf_ga = mlrose_hiive.NeuralNetwork(hidden_nodes = [3,2], algorithm = 'genetic_alg',
                                        bias = True, 
                                        learning_rate = 0.1, 
                                        max_attempts = 1000, 
                                        max_iters = i)
    clf_ga.fit(X_train, y_train)
    y_pred = clf_ga.predict(X_test)
    loss_list_ga.append((i, clf_ga.loss))
    
    
#"""
    


# In[6]:


plt.plot(*zip(*loss_list_nn), marker = 'o', markersize = 5, color='orange', label = "Backpropagation")
plt.plot(*zip(*loss_list_rh), marker = 'o', markersize = 5, color='palegreen', label = "Random Hill Climbing")
plt.plot(*zip(*loss_list_sa), marker = 'o', markersize = 5, color='steelblue', label = "Simulated Annealing")
plt.plot(*zip(*loss_list_ga), marker = 'o', markersize = 5, color='darkred', label = "Genetic Algorithm")
plt.xlabel("Loss function")
plt.ylabel("Number of iterations")

plt.legend()
plt.show()


# ## Accuracy and time

# In[62]:


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)


print("Running backpropagation")
start_time = time.time()
clf_nn =  mlrose_hiive.NeuralNetwork(hidden_nodes=[5], 
                                     activation='sigmoid',
                                     algorithm='gradient_descent',
                                     max_iters=1000, 
                                     bias=False,
                                     learning_rate=0.001,
                                     early_stopping=True,
                                     max_attempts=1000,
                                    random_state=1)

clf_nn.fit(X_train, y_train)
y_pred = clf_nn.predict(X_test)

#print("type, y-test",type(y_test))
#print("y test", y_test)
#print("y predict", y_pred)
#print("type, y-pred", type(y_pred))
end_time = time.time()

time_nn = end_time-start_time
score_nn = accuracy_score(y_test, y_pred)

print("score_nn", score_nn)
print("time_nn", time_nn)


# In[63]:


print("Running Random Hill Climbing")
start_time = time.time()
clf_rh = mlrose_hiive.NeuralNetwork(hidden_nodes=[5],
                                     activation='sigmoid',
                                     algorithm='random_hill_climb',
                                     max_iters=1000, 
                                     bias=False,
                                     learning_rate=0.001,
                                     early_stopping=True,
                                     max_attempts=1000, random_state=1)
clf_rh.fit(X_train, y_train)
y_pred = clf_rh.predict(X_test)

#print(y_pred)
end_time = time.time()

time_rh = end_time-start_time
score_rh = accuracy_score(y_test, y_pred)

print("score_rh", score_rh)
print("time_rh", time_rh)


# In[59]:


print("Running ranodm simulated annealing")
start_time = time.time()
clf_sa = mlrose_hiive.NeuralNetwork(hidden_nodes=[5], 
                                     activation='sigmoid',
                                     algorithm='simulated_annealing',
                                     max_iters=1000, 
                                     bias=False,
                                     learning_rate=0.001,
                                     early_stopping=True,
                                     max_attempts=1000, random_state=1)
clf_sa.fit(X_train, y_train)
y_pred = clf_sa.predict(X_test)

end_time = time.time()

time_sa = end_time-start_time
score_sa = accuracy_score(y_test, y_pred)

print("score_sa", score_sa)
print("time_sa", time_sa)


# In[61]:


print("Running ranodm genetic algorithm")
start_time = time.time()
clf_ga = mlrose_hiive.NeuralNetwork(hidden_nodes=[5], 
                                     activation='sigmoid',
                                     algorithm='genetic_alg',
                                     max_iters=1000, 
                                     bias=False,
                                     learning_rate=0.001,
                                     early_stopping=True,
                                     max_attempts=1000, random_state=1)
clf_ga.fit(X_train, y_train)
y_pred = clf_ga.predict(X_test)

end_time = time.time()

time_ga = end_time-start_time
score_ga = accuracy_score(y_test, y_pred)

print("score_ga", score_ga)
print("time_ga", time_ga)


# In[ ]:


print("score_nn", score_nn)
print("time_nn", time_nn)

print("score_rh", score_rh)
print("time_rh", time_rh)

print("score_sa", score_sa)
print("time_sa", time_sa)

print("score_ga", score_ga)
print("time_ga", time_ga)


# In[ ]:




