#!/usr/bin/env python
# coding: utf-8

# In[29]:


# wind quality data, red wine: https://archive.ics.uci.edu/ml/datasets/wine+quality


# In[30]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.mixture import GaussianMixture
from sklearn.metrics.cluster import normalized_mutual_info_score

from yellowbrick.cluster import SilhouetteVisualizer
from yellowbrick.cluster import KElbowVisualizer


# In[31]:


df = pd.read_csv("winequality-red.csv", sep = ";")
df.head(5)


# In[32]:


X = df.iloc[:, :-1].values
y = df.loc[:,['quality']].values

print("this is the shape of X", X.shape)
print("this is the type of X", type(X))

print("this is the shape of y", y.shape)
print("this is the type of y", type(y))


# In[33]:


gmm= GaussianMixture(n_components=2).fit(X)
labels = gmm.predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models PCA')
plt.show()
plt.close()

print("BIC for PCA", gmm.bic(X))


# ## pca

# In[34]:


print(X.shape)


# In[35]:


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

pca = PCA(n_components = 2)
X_pca = pca.fit_transform(X)
explained_variance = pca.explained_variance_ratio_

print(X_pca.shape)


# In[36]:


gmm= GaussianMixture(n_components=2).fit(X_pca)
labels = gmm.predict(X_pca)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models PCA')
plt.show()
plt.close()

print("BIC for PCA", gmm.bic(X_pca))


# In[37]:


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


# In[38]:


# training gaussian mixture model 
from sklearn.mixture import GaussianMixture

gmm= GaussianMixture(n_components=2).fit(X_pca)
labels = gmm.predict(X_pca)

data_train, data_test, labels_train, labels_test = train_test_split(X_pca, labels, test_size=0.2, random_state=26)
nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))


# In[ ]:





# In[39]:


data_train, data_test, labels_train, labels_test = train_test_split(X_pca, labels, test_size=0.2,random_state=26)


# In[40]:


nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))


# In[ ]:





# In[ ]:





# In[41]:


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


# In[42]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_pca, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[43]:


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


# In[44]:


run_nn(X_pca, labels)


# ## ICA

# In[ ]:





# In[45]:


print(X.shape)


# In[46]:


from sklearn.datasets import load_digits
from sklearn.decomposition import FastICA

ica = FastICA(n_components = 2 )
X_ica = ica.fit_transform(X)

print(X_ica.shape)


# In[47]:


gmm= GaussianMixture(n_components=2).fit(X_ica)
labels = gmm.predict(X_ica)
plt.scatter(X_ica[:, 0], X_ica[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models ICA')
plt.show()
plt.close()

print("BIC for ICA", gmm.bic(X_ica))


# In[48]:


gmm= GaussianMixture(n_components=2).fit(X_ica)
labels = gmm.predict(X_ica)

data_train, data_test, labels_train, labels_test = train_test_split(X_ica, labels, test_size=0.2, random_state=26)
nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))


# In[49]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_ica, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[50]:


run_nn(X_ica, labels)


# ## Randomized Projection

# In[51]:


print(X.shape)


# In[52]:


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


# In[53]:


gmm= GaussianMixture(n_components=2).fit(X_srp)
labels = gmm.predict(X_srp)

data_train, data_test, labels_train, labels_test = train_test_split(X_srp, labels, test_size=0.2, random_state=26)
nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))


# In[54]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_srp, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[55]:


run_nn(X_srp, labels)


# ## Linear Discriminant Analysis.¶

# In[56]:


print(X.shape)


# In[57]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

X_lda = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)


# In[58]:


gmm= GaussianMixture(n_components=2).fit(X_lda)
labels = gmm.predict(X_lda)
plt.scatter(X_lda[:, 0], X_lda[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models RLinear Discriminant Analysisn')
plt.show()
plt.close()

print("BIC for Linear Discriminant Analysis", gmm.bic(X_lda))


# In[59]:


gmm= GaussianMixture(n_components=2).fit(X_lda)
labels = gmm.predict(X_lda)

data_train, data_test, labels_train, labels_test = train_test_split(X_lda, labels, test_size=0.2, random_state=26)
nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))


# In[60]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X_lda, labels, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[62]:


run_nn(X_lda, labels)


# In[ ]:




