#!/usr/bin/env python
# coding: utf-8

# In[1]:


# IRIS data set: https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data


# In[25]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.cluster import KMeans
from sklearn.metrics.cluster import normalized_mutual_info_score
from yellowbrick.cluster import SilhouetteVisualizer
from yellowbrick.cluster import KElbowVisualizer


import  seaborn as sns


# In[26]:


url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
df = pd.read_csv(url, names=['sepal length','sepal width','petal length','petal width','target'])
df.head(5)


# In[ ]:





# In[27]:


# Import label encoder
from sklearn import preprocessing
# label_encoder object knows how to understand word labels.
label_encoder = preprocessing.LabelEncoder()
# Encode labels in column 'species'.
df['target']= label_encoder.fit_transform(df['target'])
df['target'].unique()

df.head(5)


# In[30]:


df["target"].value_counts().plot.bar(color='darkBlue')
plt.ylabel("Numbers")
plt.xlabel("target")
plt.ylim((0,70))
plt.legend()
plt.close()
sns.countplot(df['target'])
plt.ylim((0,70))


# In[6]:


features = ['sepal length', 'sepal width', 'petal length', 'petal width']

# Separating out the features and targets
X = df.loc[:, features].values
y = df.loc[:,['target']].values

print("this is the shape of X", X.shape)
print("this is the type of X", type(X))

print("this is the shape of y", y.shape)
print("this is the type of y", type(y))


# 

# ## Start clustering process: 

# In[7]:


from yellowbrick.cluster import KElbowVisualizer
model = KMeans()
visualizer = KElbowVisualizer(model, k=(1,5))

visualizer.fit(X)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure


# In[ ]:





# In[8]:


kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[9]:


from yellowbrick.cluster import SilhouetteVisualizer

visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[10]:


plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering with k = 2')
plt.show()


# In[11]:


score_list = []
for i in range(2, 5):
    kmeans = KMeans(n_clusters = i)
    KModel = kmeans.fit(X)
    y_kmeans = KModel.labels_
    visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')
    visualizer.fit(X)  
    #score = visualizer.silhouette_score_
    score_list.append((i,visualizer.silhouette_score_))
    plt.close()
plt.plot(*zip(*score_list))
plt.title("Silhouette Score versus K values")
plt.xlabel("K values")
plt.ylabel("Silhouette Score")
plt.show()
print(score_list)


# In[12]:


y = y.flatten()
print("NMI score: %.6f" % normalized_mutual_info_score(y,y_kmeans))


# In[ ]:





# In[13]:


#print(y.shape)
#print(y)
y = y.flatten()
pd.crosstab(y_kmeans, y)


# In[14]:


from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_kmeans, y)
import seaborn as sns; sns.set()

ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Reds")


# In[15]:


# percentage of miss classification
def miss_classification_rate(miss, total):
    miss_classification_rate = miss/total*100
    return miss_classification_rate


# In[16]:


miss = 16
total = 150
miss_classification_rate(miss, total)


# In[ ]:




