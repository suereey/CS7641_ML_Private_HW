#!/usr/bin/env python
# coding: utf-8

# In[1]:


# wind quality data, red wine: https://archive.ics.uci.edu/ml/datasets/wine+quality


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.cluster import KMeans
from sklearn.metrics.cluster import normalized_mutual_info_score
from yellowbrick.cluster import SilhouetteVisualizer
from yellowbrick.cluster import KElbowVisualizer

import  seaborn as sns


# In[3]:


df = pd.read_csv("winequality-red.csv", sep = ";")
df.head(5)


# In[4]:


df["quality"].value_counts().plot.bar(color='darkBlue')
plt.ylabel("Numbers")
plt.xlabel("quality")
plt.ylim((0,1000))
plt.legend()
plt.close()
plt.ylim((0,1000))
sns.countplot(df['quality'])


# In[5]:


X = df.iloc[:, :-1].values
y = df.loc[:,['quality']].values

print("this is the shape of X", X.shape)
print("this is the type of X", type(X))

print("this is the shape of y", y.shape)
print("this is the type of y", type(y))


# ## nueral network -A1

# In[6]:


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import learning_curve
from sklearn import datasets


import time
from sklearn.model_selection import ShuffleSplit
from sklearn.neural_network import MLPClassifier


# In[7]:


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.2)


# In[8]:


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


# In[9]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X, y, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[10]:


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





# In[11]:


def run_nn(X):
    start_time = time.time()
    X_train, X_test, y_train, y_test = train_test_split(X, y,test_size = 0.2)

    clf = MLPClassifier(solver='lbfgs', activation = 'logistic', max_iter=3000)
   
    clf.fit(X_train, y_train)
    train_predict = clf.predict(X_train)
    test_predict = clf.predict(X_test)
    print("Run time: --- %s seconds ---" % (time.time() - start_time))
    acc = accuracy_score(y_test, test_predict)
    print("accuracy score: " , acc)
    return 


# In[12]:


run_nn(X)


# ## nn-with pca, ica, random projection, and the last one

# In[ ]:





# ## PCA

# In[51]:


print(X.shape)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_

print(X_pca.shape)


# In[52]:


run_nn(X_pca)


# In[57]:


title = "Learning Curves for Neural Network PCA"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_pca, y, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# ## ICA

# In[58]:


print(X.shape)

from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 2 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)


# In[59]:


run_nn(X_ica)


# In[60]:


title = "Learning Curves for Neural Network ICA"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_ica, y, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# ## Randomized Projection

# In[61]:


print(X.shape)

from sklearn.datasets import load_digits
from sklearn.random_projection import SparseRandomProjection


srp = SparseRandomProjection(random_state=20, n_components=2)
X_srp = srp.fit_transform(X)

print(X_srp.shape)


# In[62]:


run_nn(X_srp)


# In[63]:


title = "Learning Curves for Neural Network RP"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_srp, y, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# ## Linear Discriminant Analysis.

# In[13]:


print(X.shape)


# In[14]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)

print(X_lda.shape)


# In[15]:


run_nn(X_lda)


# In[16]:


title = "Learning Curves for Neural Network LDA"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_lda, y, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[ ]:




