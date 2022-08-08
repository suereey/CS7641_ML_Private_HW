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


# ## PCA

# In[47]:


print(X.shape)


# In[48]:


cov = np.cov(X.T)
eig_val, eig_vec = np.linalg.eig(cov)
print('Eigenvalues = ', eig_val, "length", eig_val.shape, "type", type(eig_val))

plt.plot(eig_val)
plt.ylim((0, 1200))
plt.xlim((0, 12))
plt.xlabel("features")
plt.ylabel("eigenvalues")
plt.show()


# In[ ]:





# In[49]:


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_

print(X_pca.shape)


# In[50]:


cov = np.cov(X_pca.T)
eig_val, eig_vec = np.linalg.eig(cov)
print('Eigenvalues = ', eig_val, "length", eig_val.shape)
print('Eigenvectors = ', eig_vec, "length",eig_vec.shape)


# In[51]:


kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_pca)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[52]:


visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_pca)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[53]:


plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering PCA')
plt.show()


# In[ ]:





# In[66]:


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

clusters = KMeans(n_clusters=2).fit_predict(X_pca)
print(type(clusters))
augmented_data = np.c_[X_pca, clusters]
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


# In[55]:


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


# In[56]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, augmented_data, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[57]:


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


# In[58]:


run_nn(augmented_data, labels)


# ## ICA

# In[33]:


print(X.shape)


# In[34]:


from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 2 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)


# In[35]:


kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_ica)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[ ]:





# In[36]:


visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_ica)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[37]:


plt.scatter(X_ica[:, 0], X_ica[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering ICA')
plt.show()


# In[38]:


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
for i in range(2,12):
    kurt_list.append(kurt_fun(i))
    
plt.plot(*zip(*kurt_list))
plt.xlabel("number of components")
plt.ylabel("kurtosis")
plt.ylim((0, 12))
plt.show()


# In[39]:


from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 10 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)

kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_ica)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[40]:


visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_ica)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)

plt.scatter(X_ica[:, 0], X_ica[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering ICA')
plt.show()


# In[41]:


clusters = KMeans(n_clusters=2).fit_predict(X_ica)
augmented_data = np.c_[X_ica, clusters]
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
plt.close()

title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, augmented_data, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[42]:


run_nn(augmented_data, labels)


# ## Randomized Projection

# In[43]:


print(X.shape)


# In[44]:


from sklearn.datasets import load_digits
from sklearn.random_projection import SparseRandomProjection


srp = SparseRandomProjection(random_state=200, n_components=2)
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

plt.scatter(X_srp[:, 0], X_srp[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering Randomized Projection')
plt.show()


# In[45]:


clusters = KMeans(n_clusters=2).fit_predict(X_srp)
augmented_data = np.c_[X_srp, clusters]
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
plt.close()

title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, augmented_data, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[46]:


run_nn(augmented_data, labels)


# In[ ]:





# ## Linear Discriminant Analysis.

# In[59]:


print(X.shape)


# In[60]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)


# In[61]:


kmeans = KMeans(n_clusters = 2)
KModel = kmeans.fit(X_lda)
y_kmeans = KModel.labels_

print("this is the shape of y_kmeans", y_kmeans.shape)
print("this is the type of y_kmeans", type(y_kmeans))


# In[62]:


visualizer = SilhouetteVisualizer(KModel, colors='yellowbrick')

visualizer.fit(X_lda)        # Fit the data to the visualizer
visualizer.show()        # Finalize and render the figure
print("this is the silhouette_score_", visualizer.silhouette_score_)


# In[63]:


plt.scatter(X_lda[:, 0], X_lda[:, 1], c=y_kmeans, s=20, cmap='viridis')

centers = kmeans.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.5)
plt.title('K-means clustering Linear Discriminant Analysis')
plt.show()


# In[64]:


clusters = KMeans(n_clusters=2).fit_predict(X_lda)
augmented_data = np.c_[X_lda, clusters]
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
plt.close()

title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, augmented_data, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[65]:


run_nn(augmented_data, labels)


# In[ ]:




