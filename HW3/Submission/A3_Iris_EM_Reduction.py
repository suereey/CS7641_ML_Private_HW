#!/usr/bin/env python
# coding: utf-8

# In[1]:


# IRIS data set: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.mixture import GaussianMixture
from sklearn.metrics.cluster import normalized_mutual_info_score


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


# In[26]:


gmm= GaussianMixture(n_components=2).fit(X)
labels = gmm.predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models PCA')
plt.show()
plt.close()

print("BIC for PCA", gmm.bic(X))


# ## PCA

# In[6]:


print(X.shape)


# In[7]:


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_

print(X_pca.shape)

gmm= GaussianMixture(n_components=2).fit(X_pca)
labels = gmm.predict(X_pca)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models PCA')
plt.show()
plt.close()

print("BIC for PCA", gmm.bic(X_pca))


# ## ICA

# In[8]:


print(X.shape)


# In[9]:


from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 2 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)

gmm= GaussianMixture(n_components=2).fit(X_ica)
labels = gmm.predict(X_ica)
plt.scatter(X_ica[:, 0], X_ica[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models ICA')
plt.show()
plt.close()

print("BIC for ICA", gmm.bic(X_ica))


# ## Randomized Projection

# In[10]:


print(X.shape)


# In[ ]:





# In[24]:


from sklearn.datasets import load_digits
from sklearn.random_projection import SparseRandomProjection
srp = SparseRandomProjection(random_state=280, n_components=2)
X_srp = srp.fit_transform(X)

gmm= GaussianMixture(n_components=2).fit(X_srp)
labels = gmm.predict(X_srp)
plt.scatter(X_srp[:, 0], X_srp[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models Randomized Projection')
plt.show()
plt.close()

print("BIC for Randomized Projection", gmm.bic(X_srp))


# ## Linear Discriminant Analysis.¶

# In[13]:


print(X.shape)


# In[14]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)

gmm= GaussianMixture(n_components=2).fit(X_lda)
labels = gmm.predict(X_lda)
plt.scatter(X_lda[:, 0], X_lda[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models RLinear Discriminant Analysisn')
plt.show()
plt.close()

print("BIC for Linear Discriminant Analysis", gmm.bic(X_lda))


# In[ ]:




