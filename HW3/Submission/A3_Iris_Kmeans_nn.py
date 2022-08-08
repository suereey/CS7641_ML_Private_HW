#!/usr/bin/env python
# coding: utf-8

# In[1]:


# IRIS data set: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.cluster import KMeans
from sklearn.metrics.cluster import normalized_mutual_info_score
from yellowbrick.cluster import SilhouetteVisualizer
from yellowbrick.cluster import KElbowVisualizer


# In[3]:


url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
df = pd.read_csv(url, names=['sepal length','sepal width','petal length','petal width','target'])
df.head(5)


# In[4]:


# Import label encoder
from sklearn import preprocessing
# label_encoder object knows how to understand word labels.
label_encoder = preprocessing.LabelEncoder()
# Encode labels in column 'species'.
df['target']= label_encoder.fit_transform(df['target'])
df['target'].unique()

df.head(5)


# In[5]:


features = ['sepal length', 'sepal width', 'petal length', 'petal width']

# Separating out the features and targets
X = df.loc[:, features].values
y = df.loc[:,['target']].values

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
plot_learning_curve(estimator, title, X, y, ylim=(0.6, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[ ]:





# In[10]:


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


# In[11]:


run_nn(X)


# ## nn-with pca, ica, random projection, and the last one

# In[12]:


print(X.shape)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_

print(X_pca.shape)


# In[13]:


run_nn(X_pca)


# In[14]:


title = "Learning Curves for Neural Network PCA"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_pca, y, ylim=(0.6, 1.2), cv=cv, n_jobs=4)

plt.show()


# 

# ## ICA

# In[15]:


print(X.shape)

from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 2 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)


# In[16]:


run_nn(X_ica)


# In[17]:


title = "Learning Curves for Neural Network ICA"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_ica, y, ylim=(0.6, 1.2), cv=cv, n_jobs=4)

plt.show()


# ## Randomized Projection¶

# In[18]:


print(X.shape)

from sklearn.datasets import load_digits
from sklearn.random_projection import SparseRandomProjection


srp = SparseRandomProjection(random_state=20, n_components=2)
X_srp = srp.fit_transform(X)

print(X_srp.shape)


# In[19]:


run_nn(X_srp)


# In[20]:


title = "Learning Curves for Neural Network RP"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_srp, y, ylim=(0.6, 1.2), cv=cv, n_jobs=4)

plt.show()


# ## Linear Discriminant Analysis.

# In[21]:


print(X.shape)


# In[22]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)

print(X_lda.shape)


# In[23]:


run_nn(X_lda)


# In[24]:


title = "Learning Curves for Neural Network LDA"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_lda, y, ylim=(0.6, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




