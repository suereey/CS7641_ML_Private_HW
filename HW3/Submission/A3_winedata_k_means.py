#!/usr/bin/env python
# coding: utf-8

# In[1]:


# wind quality data, red wine: https://archive.ics.uci.edu/ml/datasets/wine+quality


# In[16]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.cluster import KMeans
from sklearn.metrics.cluster import normalized_mutual_info_score
from yellowbrick.cluster import SilhouetteVisualizer
from yellowbrick.cluster import KElbowVisualizer


# In[17]:


df = pd.read_csv("winequality-red.csv", sep = ";")
df.head(5)


# In[18]:


df["quality"].value_counts().plot.bar(color='darkBlue')
plt.ylabel("Numbers")
plt.xlabel("quality")
plt.ylim((0,1000))
plt.legend()


# In[19]:


X = df.iloc[:, :-1].values
y = df.loc[:,['quality']].values

print("this is the shape of X", X.shape)
print("this is the type of X", type(X))

print("this is the shape of y", y.shape)
print("this is the type of y", type(y))


# ## Start clustering process: 

# In[20]:


# select teh best k
model = KMeans()
visualizer = KElbowVisualizer(model, k=(2,13))

visualizer.fit(X)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure


# In[22]:


kmeans = KMeans(n_clusters = 5)
KModel = kmeans.fit(X)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[ ]:





# In[23]:


visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[24]:


plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering with k = 7')
plt.show()


# In[10]:


score_list = []
for i in range(2, 13):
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


# In[27]:


kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[28]:


visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[29]:


print(X.shape)
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering with k = 2')
plt.show()


# ## nn after clustering

# In[ ]:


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


# In[37]:


clusters = KMeans(n_clusters=2).fit_predict(X)
augmented_data = np.c_[X, clusters]
labels= KModel.labels_
data_train, data_test, labels_train, labels_test = train_test_split(augmented_data, labels, test_size=0.2,
                                                                    random_state=26)
nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))
plt.figure()
plt.ylabel('Error')
plt.xlabel('Epochs')
plt.title("Learning rate = 1")
plt.plot(nn_classifier.loss_curve_)
plt.show()


# In[39]:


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


# In[40]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, augmented_data, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[41]:


def run_nn(X, y):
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


# In[42]:


run_nn(augmented_data, labels)


# In[ ]:




