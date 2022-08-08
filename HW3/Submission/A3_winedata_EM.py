#!/usr/bin/env python
# coding: utf-8

# In[1]:


# wind quality data, red wine: https://archive.ics.uci.edu/ml/datasets/wine+quality


# In[2]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.mixture import GaussianMixture
from sklearn.metrics.cluster import normalized_mutual_info_score


# In[3]:


df = pd.read_csv("winequality-red.csv", sep = ";")
df.head(5)


# In[4]:


X = df.iloc[:, :-1].values
y = df.loc[:,['quality']].values

print("this is the shape of X", X.shape)
print("this is the type of X", type(X))

print("this is the shape of y", y.shape)
print("this is the type of y", type(y))


# ## Start clustering process: 

# In[5]:


gmm= GaussianMixture(n_components=6).fit(X)
labels = gmm.predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels, s=20, cmap='viridis')

plt.title('Gaussian Mixture Models')
plt.show()


# In[6]:


import itertools

from scipy import linalg
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn import mixture


# In[7]:


lowest_bic = np.infty
bic = []
n_components_range = range(1, 15)
cv_types = ["spherical", "tied", "diag", "full"]
for cv_type in cv_types:
    for n_components in n_components_range:
        # Fit a Gaussian mixture with EM
        gmm = mixture.GaussianMixture(
            n_components=n_components, covariance_type=cv_type
        )
        gmm.fit(X)
        bic.append(gmm.bic(X))
        if bic[-1] < lowest_bic:
            lowest_bic = bic[-1]
            best_gmm = gmm

bic = np.array(bic)
color_iter = itertools.cycle(["navy", "turquoise", "cornflowerblue", "darkorange"])
clf = best_gmm
bars = []

# Plot the BIC scores
plt.figure(figsize=(8, 6))
spl = plt.subplot(2, 1, 1)
for i, (cv_type, color) in enumerate(zip(cv_types, color_iter)):
    xpos = np.array(n_components_range) + 0.2 * (i - 2)
    bars.append(
        plt.bar(
            xpos,
            bic[i * len(n_components_range) : (i + 1) * len(n_components_range)],
            width=0.2,
            color=color,
        )
    )
plt.xticks(n_components_range)
plt.ylim([bic.min() * 1.01 - 0.01 * bic.max(), bic.max()])
plt.title("BIC score per model")
xpos = (
    np.mod(bic.argmin(), len(n_components_range))
    + 0.65
    + 0.2 * np.floor(bic.argmin() / len(n_components_range))
)
plt.text(xpos, bic.min() * 0.97 + 0.03 * bic.max(), "*", fontsize=14)
spl.set_xlabel("Number of components")
spl.legend([b[0] for b in bars], cv_types)

# Plot the winner
splot = plt.subplot(2, 1, 2)
Y_ = clf.predict(X)
for i, (mean, cov, color) in enumerate(zip(clf.means_, clf.covariances_, color_iter)):
    v, w = linalg.eigh(cov)
    if not np.any(Y_ == i):
        continue
    plt.scatter(X[Y_ == i, 0], X[Y_ == i, 1], 0.8, color=color)

    # Plot an ellipse to show the Gaussian component
    angle = np.arctan2(w[0][1], w[0][0])
    angle = 180.0 * angle / np.pi  # convert to degrees
    v = 2.0 * np.sqrt(2.0) * np.sqrt(v)
    ell = mpl.patches.Ellipse(mean, v[0], v[1], 180.0 + angle, color=color)
    ell.set_clip_box(splot.bbox)
    ell.set_alpha(0.5)
    splot.add_artist(ell)

plt.xticks(())
plt.yticks(())
plt.title(
    f"Selected GMM: {best_gmm.covariance_type} model, "
    f"{best_gmm.n_components} components"
)
plt.subplots_adjust(hspace=0.35, bottom=0.02)
plt.show()


# In[8]:


gmm= GaussianMixture(n_components=6).fit(X)
labels = gmm.predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels, s=20, cmap='viridis')
plt.title('Gaussian Mixture Models')
plt.show()


# In[9]:


gmm= GaussianMixture(n_components=2).fit(X)
labels = gmm.predict(X)
plt.scatter(X[:, 0], X[:, 1], c=labels, s=20, cmap='viridis')
plt.title('Gaussian Mixture Models')
plt.show()


# In[10]:


print(gmm.bic(X))


# 

# In[11]:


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


# In[12]:


gmm= GaussianMixture(n_components=2).fit(X)
labels = gmm.predict(X)

data_train, data_test, labels_train, labels_test = train_test_split(X, y, test_size=0.2,
                                                                    random_state=26)

nn_classifier = MLPClassifier(activation="relu", alpha=1000000, hidden_layer_sizes=(100,), learning_rate_init=1)
nn_classifier.fit(data_train, labels_train)
labels_pred = nn_classifier.predict(data_test)
print(accuracy_score(labels_test, labels_pred))


# In[13]:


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


# In[15]:


title = "Learning Curves for Neural Network"
cv = ShuffleSplit(n_splits=100, test_size=0.2)

estimator = MLPClassifier(solver='adam',max_iter=3000)
plot_learning_curve(estimator, title, X, y, ylim=(0.2, 1.2), cv=cv, n_jobs=4)

plt.show()


# In[18]:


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


# In[19]:


run_nn(X, y)


# In[ ]:




