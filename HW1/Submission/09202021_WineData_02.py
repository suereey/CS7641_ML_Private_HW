#!/usr/bin/env python
# coding: utf-8

# # Data set 02
# - Wine quality: https://archive.ics.uci.edu/ml/datasets/wine+quality

# ## 1. Data cleaning

# In[1]:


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

data = pd.read_csv("winequality-red.csv", sep = ";")
data.head()
sns.countplot(data["quality"]).set(title='Count number of wines in different quanlity')


# In[2]:


# preprocessing
# 1. seperate the quality into 2 bins
bins = (2, 6.5, 8)
group_names = ["bad", "good"]
data["quality"] = pd.cut(data["quality"], bins = bins, labels = group_names)
data["quality"].unique()


# In[3]:


label_quality = LabelEncoder()
data["quality"] = label_quality.fit_transform(data["quality"])
data.head(10)


# In[4]:


data["quality"].value_counts()
# High quality: 217
sns.countplot(data["quality"]).set(title='Count number of wines in different quanlity')


# In[5]:


X = data.drop("quality", axis = 1)
y = data["quality"]


# ## 2. Machine Learning Models
# ### 2.1. Decision tree model

# In[6]:


def plot_learning_curve(estimator, title, X, y, ylim=None, cv=None,
                        n_jobs=1, train_sizes=np.linspace(.1, 1.0, 5)):
  
    plt.figure()
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    plt.grid()

    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1,
                     color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r",
             label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g",
             label="Cross-validation score")

    plt.legend(loc="best")
    return plt

title = "Learning Curves for Decision Tree"
cv = ShuffleSplit(n_splits=100, test_size=0.2, random_state=0)

estimator = DecisionTreeClassifier()
plot_learning_curve(estimator, title, X, y, ylim=(0.7, 1.01), cv=cv, n_jobs=4)

plt.show()


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0, test_size=0.2)

clf = DecisionTreeClassifier(random_state=0)
path = clf.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas, impurities = path.ccp_alphas, path.impurities


fig, ax = plt.subplots()
ax.plot(ccp_alphas[:-1], impurities[:-1], marker='o', drawstyle="steps-post")
ax.set_xlabel("effective alpha")
ax.set_ylabel("total impurity of leaves")
ax.set_title("Total Impurity vs effective alpha for training set")

clfs = []
for ccp_alpha in ccp_alphas:
    clf = DecisionTreeClassifier(random_state=0, ccp_alpha=ccp_alpha)
    clf.fit(X_train, y_train)
    clfs.append(clf)
print("Number of nodes in the last tree is: {} with ccp_alpha: {}".format(
      clfs[-1].tree_.node_count, ccp_alphas[-1]))

clfs = clfs[:-1]
ccp_alphas = ccp_alphas[:-1]

node_counts = [clf.tree_.node_count for clf in clfs]
depth = [clf.tree_.max_depth for clf in clfs]
fig, ax = plt.subplots(2, 1)
ax[0].plot(ccp_alphas, node_counts, marker='o', drawstyle="steps-post")
ax[0].set_xlabel("alpha")
ax[0].set_ylabel("number of nodes")
ax[0].set_title("Number of nodes vs alpha")
ax[1].plot(ccp_alphas, depth, marker='o', drawstyle="steps-post")
ax[1].set_xlabel("alpha")
ax[1].set_ylabel("depth of tree")
ax[1].set_title("Depth vs alpha")
fig.tight_layout()

train_scores = [clf.score(X_train, y_train) for clf in clfs]
test_scores = [clf.score(X_test, y_test) for clf in clfs]

fig, ax = plt.subplots()
ax.set_xlabel("Alpha")
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy vs alpha for training and testing sets")
ax.plot(ccp_alphas, train_scores, marker='o', label="train",
        drawstyle="steps-post")
ax.plot(ccp_alphas, test_scores, marker='o', label="test",
        drawstyle="steps-post")
#plt.xlim([0,0.0018])
plt.xlim([0,0.004])
plt.ylim([0.875,1.025])
plt.ticklabel_format(axis="x")
#plt.ticklabel_format(axis="x", style="sci", scilimits=(0,0))
ax.legend()
plt.show()

#ccp_alpha = 0.0007


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)

def tree_acc(criterion, max_features):
    dt_model =DecisionTreeClassifier(max_features = max_features, criterion=criterion,ccp_alpha=0.0025)
    dt_model.fit(X_train, y_train)

    predictions = dt_model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(criterion, max_features, acc)
list_01 = ["gini", "entropy"]
list_02 = ["auto", "sqrt", "log2"]

for i in list_01:
    for j in list_02:
        tree_acc(i, j)


# In[ ]:


# Decision tree model accuracy with ccp_alpha = 0.0007, train with all data, with split 0.2/0.8.
start_time = time.time()
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)

dt_model =DecisionTreeClassifier(max_features = "log2", criterion='entropy',ccp_alpha=0.0025)
dt_model.fit(X_train, y_train)

predictions = dt_model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print("Run time: --- %s seconds ---" % (time.time() - start_time))
print("entropy acc", acc)


# In[ ]:





# ### 2.2 Neural_network

# In[105]:


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)
# learning curve
def plot_learning_curve(estimator, title, X, y, ylim=None, cv=None,
                        n_jobs=1, train_sizes=np.linspace(.1, 1.0, 5)):
  
    plt.figure()
    plt.title(title)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("Training examples")
    plt.ylabel("Score")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=n_jobs, train_sizes=train_sizes)
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    plt.grid()

    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1,
                     color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r",
             label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g",
             label="Cross-validation score")

    plt.legend(loc="best")
    return plt



title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X, y, ylim=(0.80, 1), cv=cv, n_jobs=4)

plt.show()


# In[108]:


# Loss function
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)
X_tr,X_val,y_tr,y_val=train_test_split(X_train,y_train,test_size=0.2)
mlp=MLPClassifier(solver='adam',max_iter=3000)
mlp.fit(X_train,y_train)
#print (mlp.score(X_train,y_train))
plt.plot(mlp.loss_curve_, label = "training")
mlp.fit(X_val,y_val)
plt.plot(mlp.loss_curve_, label = "cross validation")
plt.legend()
plt.xlabel("Number of iterations")
plt.ylabel("Loss function")
plt.title("Loss versus iterations")


# In[ ]:





# In[119]:


# tunining 2 parameters for MLP
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)

def mlp_acc(activation, solver):
    mlp=MLPClassifier(activation = activation, solver = solver,max_iter=3000)
    mlp.fit(X_train,y_train)

    predictions = mlp.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(activation, solver, acc)
list_01 = ["identity", "logistic", "tanh", "relu"]
list_02 = ["lbfgs", "sgd", "adam"]

for i in list_01:
    for j in list_02:
        mlp_acc(i, j)


# In[120]:


start_time = time.time()
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)

clf = MLPClassifier(solver='lbfgs', activation = 'logistic', max_iter=3000)
   
clf.fit(X_train, y_train)
train_predict = clf.predict(X_train)
test_predict = clf.predict(X_test)
print("Run time: --- %s seconds ---" % (time.time() - start_time))
acc = accuracy_score(y_test, test_predict)
print("the accuracy is", acc)


# ### 2.3 Boosting

# In[150]:


clf = AdaBoostClassifier(n_estimators=100)
clf.fit(X_train, y_train)
AdaBoostClassifier(n_estimators=100, random_state=0)
train_predict = clf.predict(X_train)
test_predict = clf.predict(X_test)
acc = accuracy_score(y_test, test_predict)

print(acc)


# In[151]:


clf = AdaBoostClassifier(n_estimators=1000)
plot_learning_curve(clf, "Adaboost with n_estimators 1000", X, y, ylim=[0.5,1.1])

#clf = GradientBoostingClassifier(n_estimators=500, learning_rate=0.001, max_depth=3, random_state=0, max_leaf_nodes=5)
clf = GradientBoostingClassifier(n_estimators=1000)
plot_learning_curve(clf, "Gradient Boosting with n_estimators 1000", X, y, ylim=[0.5,1.1])


# In[207]:


def boosting_model(i):
    Boost_model=GradientBoostingClassifier(learning_rate = i, n_estimators=1000, min_samples_leaf = 10)
    Boost_model.fit(X_train,y_train)
    predictions = Boost_model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    return(acc)
boosting_model(1)
i = 0.1
boost_list = []
while i <= 1:
    a = boosting_model(i)
    boost_list.append((i, a))
    i = i+0.05


plt.plot(*zip(*boost_list))
plt.xlabel("learning rate")
plt.ylabel("accuracy")
plt.title("Learning rate versus accuracy")
plt.show()


# In[194]:


def boosting_model(learning_rate, criterion):
    Boost_model=GradientBoostingClassifier(criterion = criterion, learning_rate = learning_rate, n_estimators=1000, min_samples_leaf = 5)
    Boost_model.fit(X_train,y_train)
    predictions = Boost_model.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    return(acc)


criterion = ["friedman_mse", "mse", "mae"]

i = 0.1
fm_boost_list = []
while i <= 1:
    a = boosting_model(i, "friedman_mse")
    fm_boost_list.append((i, a))
    i = i+0.1
    
i = 0.1
mse_boost_list = []
while i <= 1:
    a = boosting_model(i, "mse")
    mse_boost_list.append((i, a))
    i = i+0.1
    
i = 0.1
mae_boost_list = []
while i <= 1:
    a = boosting_model(i, "mae")
    mae_boost_list.append((i, a))
    i = i+0.1

plt.plot(*zip(*fm_boost_list), label = "friedman_mse")
plt.plot(*zip(*mse_boost_list), label = "mse")
plt.plot(*zip(*mae_boost_list), label = "mae")
plt.legend()
plt.xlabel("learning rate")
plt.ylabel("accuracy")
plt.title("Learning rate versus accuracy")
plt.show()


# In[195]:


start_time = time.time()
clf = GradientBoostingClassifier(criterion = "mse", learning_rate = 0.7, n_estimators=1000, min_samples_leaf = 5)
clf.fit(X_train, y_train)
train_predict = clf.predict(X_train)
test_predict = clf.predict(X_test)
print("Run time: --- %s seconds ---" % (time.time() - start_time))
acc = accuracy_score(y_test, test_predict)

print(acc)


# In[ ]:





# ## 2.4 SVM

# In[ ]:


from sklearn import datasets
from sklearn import svm
from sklearn.metrics import accuracy_score

def svm_function(input_kernel):
    svc = svm.SVC(kernel=input_kernel)
    svc.kernel
    svc.fit(X_train, y_train)
    predictions = svc.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    plot_learning_curve(svc, input_kernel + " SVM Learning Curve", X, y, ylim=[0,1])


# In[ ]:


svm_function("linear")
svm_function("rbf")


# In[222]:


def linear_iter(i):
    linear_svc = svm.SVC(kernel='linear', max_iter = i)
    linear_svc.kernel
    linear_svc.fit(X_train, y_train)

    linear_predictions = linear_svc.predict(X_test)
    linear_acc = accuracy_score(y_test, linear_predictions)
    scores = cross_val_score(linear_svc, X, y, cv=5)
    scores = scores.mean()
    return linear_acc, scores


# In[233]:


i = 100
svm_linear_list = []
svm_linear_vc_list = []
while i < 600000:
    training_acc = linear_iter(i)[0]
    vc_acc = linear_iter(i)[1]
    svm_linear_list.append((i, training_acc))
    svm_linear_vc_list.append((i, vc_acc))
    i = i*5
plt.plot(*zip(*svm_linear_list), label = "traning")
plt.plot(*zip(*svm_linear_vc_list), label = "cross validation")
plt.legend()
plt.xlabel("iteration")
plt.ylabel("accuracy")
plt.title("linear iteration versus accuracy")
plt.show()


# In[232]:


def svm_function(input_kernel, shrinking, probability):
    svc = svm.SVC(kernel=input_kernel, shrinking = shrinking, probability = probability)
    svc.kernel
    svc.fit(X_train, y_train)
    predictions = svc.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(input_kernel, shrinking, probability, acc)
    return (input_kernel, shrinking, probability, acc)


print("run")

# linear
shrinking = [True, False]
probability = [True, False]

for i in shrinking:
    for j in probability:
        svm_function("linear",i, j)
        print("running 01")

# rbf
for i in shrinking:
    for j in probability:
        svm_function("rbf",i, j)
        print("running 02")


# In[234]:


def rbf_iter(i):
    linear_svc = svm.SVC(kernel='rbf', max_iter = i)
    linear_svc.kernel
    linear_svc.fit(X_train, y_train)

    linear_predictions = linear_svc.predict(X_test)
    linear_acc = accuracy_score(y_test, linear_predictions)
    scores = cross_val_score(linear_svc, X, y, cv=5)
    scores = scores.mean()
    return linear_acc, scores
i = 100
svm_linear_list = []
svm_linear_vc_list = []
while i < 600000:
    training_acc = linear_iter(i)[0]
    vc_acc = linear_iter(i)[1]
    svm_linear_list.append((i, training_acc))
    svm_linear_vc_list.append((i, vc_acc))
    i = i*5
plt.plot(*zip(*svm_linear_list), label = "traning")
plt.plot(*zip(*svm_linear_vc_list), label = "cross validation")
plt.legend()
plt.xlabel("iteration")
plt.ylabel("accuracy")
plt.title("rbf iteration versus accuracy")
plt.show()


# In[238]:


start_time = time.time()
linear_svc = svm.SVC(kernel='linear',max_iter = 1000000)
linear_svc.kernel
linear_svc.fit(X_train, y_train)

linear_predictions = linear_svc.predict(X_test)
linear_acc = accuracy_score(y_test, linear_predictions)

print("linear accuracy", linear_acc)
print("Run time: --- %s seconds ---" % (time.time() - start_time))


# 

# ## 2.5 KNN

# In[7]:


# sklearn KNN
from sklearn import neighbors, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# create KNN model
knn = neighbors.KNeighborsClassifier(n_neighbors = 25, weights = 'uniform')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)

knn.fit(X_train, y_train)

prediction = knn.predict(X_test)
accuracy = metrics.accuracy_score(y_test, prediction)

#print("predictions: ", prediction)
print("accuracy: ", accuracy)

print("Run time: --- %s seconds ---" % (time.time() - start_time))


# In[ ]:


knn = neighbors.KNeighborsClassifier()
plot_learning_curve(knn, "knn learning curve", X, y, ylim=[0.5,1.1])


# In[8]:


def k_value(k):
    knn = neighbors.KNeighborsClassifier(n_neighbors = k)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)
    knn.fit(X_train, y_train)
    prediction = knn.predict(X_test)
    accuracy = metrics.accuracy_score(y_test, prediction)
    return accuracy
    


# In[9]:


k = 25
i = 2

knn_list = []
while i <= k:
    k_value(i)
    knn_list.append((i, k_value(i)))
    i = i + 1


plt.plot(*zip(*knn_list))
plt.xlim(0,25)
plt.xlabel("k neighbours")
plt.ylabel("accuracy")
plt.title("Neighbours versus accuracy")
plt.show()


# In[10]:


def knn_function(weights, algorithm):
    knn = neighbors.KNeighborsClassifier(n_neighbors = 10, weights = weights, algorithm = algorithm)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)
    knn.fit(X_train, y_train)
    prediction = knn.predict(X_test)
    acc = metrics.accuracy_score(y_test, prediction)
    print(weights, algorithm, acc)
    return (weights, algorithm, acc)

weights = ['uniform', 'distance']
algorithm = ['auto', 'ball_tree', 'kd_tree', 'brute']




for i in weights:
    for j in algorithm:
        knn_function(i, j)


# In[11]:


start_time = time.time()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2)
knn = neighbors.KNeighborsClassifier(n_neighbors = 10, weights = "distance", algorithm = "brute")
knn.fit(X_train, y_train)

prediction = knn.predict(X_test)
accuracy = metrics.accuracy_score(y_test, prediction)

#print("predictions: ", prediction)
print("accuracy: ", accuracy)

print("Run time: --- %s seconds ---" % (time.time() - start_time))


# In[ ]:




