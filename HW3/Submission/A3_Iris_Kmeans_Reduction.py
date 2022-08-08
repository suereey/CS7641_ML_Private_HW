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


# ## PCA

# In[6]:


print(X.shape)


# In[7]:


cov = np.cov(X.T)
eig_val, eig_vec = np.linalg.eig(cov)
print('Eigenvalues = ', eig_val, "length", eig_val.shape, "type", type(eig_val))

plt.plot(eig_val)
plt.ylim((0, 5))
plt.xlim((0, 4))
plt.xlabel("number of components")
plt.ylabel("eigenvalues")
plt.show()


# In[8]:


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_

print(X_pca.shape)

kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_pca)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))

visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_pca)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[9]:


plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering PCA')
plt.show()


# 

# ## ICA

# In[10]:


print(X.shape)


# In[11]:


from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 2 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)

kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_ica)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))

visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_ica)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[12]:


plt.scatter(X_ica[:, 0], X_ica[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering ICA')
plt.show()


# In[22]:


from scipy.stats import kurtosis
def kurt_fun(n_components):
    ica = FastICA(n_components = i )
    X_ica_kurt = ica.fit_transform(X)

    #print(X_ica_kurt.shape)

    kurt = pd.DataFrame(X_ica_kurt)
    #print("kurt 01", kurt.shape, kurt)
    kurt = kurt.kurt(axis=0)
    #print("kurt 02", kurt.shape, kurt)
    kurt= kurt.abs().mean()
    return (i, kurt)
kurt_list = []
for i in range(2,5):
    kurt_list.append(kurt_fun(i))
    
plt.plot(*zip(*kurt_list))
plt.xlabel("number of components")
plt.ylabel("kurtosis")
plt.ylim((0,2))
plt.show()


# In[23]:





# In[ ]:





# ## Randomized Projection¶

# In[ ]:





# In[45]:


print(X.shape)


# In[54]:


from sklearn.datasets import load_digits
from sklearn.random_projection import SparseRandomProjection


srp = SparseRandomProjection(random_state=300, n_components=2)
X_srp = srp.fit_transform(X)

print(X_srp.shape)

kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_srp)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))

visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_srp)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[55]:


plt.scatter(X_srp[:, 0], X_srp[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
#plt.ylim((-4, 1))
#plt.xlim((-1.5, 1.2))
plt.title('K-means clustering Randomized Projection')
plt.show()


# ## Linear Discriminant Analysis.

# In[17]:


print(X.shape)


# In[18]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)

kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_lda)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))

visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_lda)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[19]:


plt.scatter(X_lda[:, 0], X_lda[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering Linear Discriminant Analysis')
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




