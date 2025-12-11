#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Base code 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score


spam_data = pd.read_csv("spam.csv")

#Replacing missing values with most frequent value
for column in spam_data.columns:
    if spam_data[column].isnull().any(): 
        mode_value = spam_data[column].mode()[0]
        spam_data[column].fillna(mode_value, inplace=True)

#Check if there are any null values
print(spam_data.isnull().sum())

def split_train_test(data,test_ratio):
  np.random.seed(42) # fix the seed if you want to generate the same
  shuffled_indices = np.random.permutation(len(data))
  test_set_size = int(len(data)*test_ratio)
  test_indices = shuffled_indices[:test_set_size]
  train_indices = shuffled_indices[test_set_size:]
  return data.iloc[train_indices], data.iloc[test_indices]




# In[2]:


spam_data.to_csv('updated_spam.csv', index=False)


# In[3]:


spam_data.describe()


# In[4]:


#train and test dataset
spam_train, spam_test = train_test_split(spam_data, test_size=0.20,random_state=42)
#For 1000 instances in training set, set test size to 0.7826
#For 500 instances in training set, set test size to 0.8913


# In[5]:


spam_train.describe()


# In[6]:


spam_test.describe()


# In[7]:


#Decision tree and random forest
# First, check what columns actually exist in your dataframes
print("Spam train columns:", spam_train.columns)
print("Spam test columns:", spam_test.columns)

spam_train_data = spam_train[spam_train.columns[:4]]  
spam_train_target = spam_train["Class"] 
spam_test_data = spam_test[spam_test.columns[:4]]  
spam_test_target = spam_test["Class"]  

# Use the first two columns for plotting
#spam_train_data.plot(kind="scatter", x=spam_train.columns[0], y=spam_train.columns[1])
#spam_test_data.plot(kind="scatter", x=spam_test.columns[0], y=spam_test.columns[1])

#clf = DecisionTreeClassifier(criterion = "entropy") #Decision tree
clf50 = RandomForestClassifier(n_estimators=50, max_features = 'sqrt', random_state=42) #Random forest with base learner = 50


clf50.fit(spam_train_data, spam_train_target)


# In[8]:


spam_test_target_predict=clf50.predict(spam_test_data)
confusion_matrix(spam_test_target,spam_test_target_predict)


# In[9]:


report1 = classification_report(spam_test_target,spam_test_target_predict)
print(f"Classification Report:\n{report1}")


# In[10]:


accuracy_score(spam_test_target,spam_test_target_predict)


# In[11]:


clf500 = RandomForestClassifier(n_estimators=500, max_features = 'sqrt', random_state=42) #Random forest with base learners = 500
clf500.fit(spam_train_data, spam_train_target)


# In[12]:


spam_test_target_predict=clf500.predict(spam_test_data)
confusion_matrix(spam_test_target,spam_test_target_predict)


# In[13]:


report2 = classification_report(spam_test_target,spam_test_target_predict)
print(f"Classification Report:\n{report2}")


# In[14]:


accuracy_score(spam_test_target,spam_test_target_predict)


# In[15]:


clf5000 = RandomForestClassifier(n_estimators=1000, max_features = 'sqrt', random_state=42) #Random forest with base learners = 5000
clf5000.fit(spam_train_data, spam_train_target)


# In[16]:


spam_test_target_predict=clf5000.predict(spam_test_data)
confusion_matrix(spam_test_target,spam_test_target_predict)


# In[17]:


report3 = classification_report(spam_test_target,spam_test_target_predict)
print(f"Classification Report:\n{report3}")


# In[18]:


accuracy_score(spam_test_target,spam_test_target_predict)


# In[19]:


from sklearn.naive_bayes import GaussianNB

#Decision Tree
clf_dt = DecisionTreeClassifier(criterion = "entropy")
clf_dt.fit(spam_train_data, spam_train_target)

#Gaussian Naive Bayes 
clf_gnb = GaussianNB()
clf_gnb.fit(spam_train_data, spam_train_target)

#Logistic Regression
LRI = LogisticRegression()
LRI.fit(spam_train_data, spam_train_target)


# In[20]:


from sklearn.ensemble import VotingClassifier
#Majority Voting Rule
clf_mvr = VotingClassifier(estimators=[('lr', LRI), ('dt', clf_dt), ('gnb', clf_gnb)], voting='hard')
clf_mvr.fit(spam_train_data, spam_train_target)


# In[21]:


spam_test_target_predict=clf_mvr.predict(spam_test_data)
confusion_matrix(spam_test_target,spam_test_target_predict)


# In[22]:


report_mvr = classification_report(spam_test_target,spam_test_target_predict)
print(f"Classification Report:\n{report_mvr}")


# In[23]:


accuracy_score(spam_test_target,spam_test_target_predict)


# In[24]:


#Adaboost classifier
clf_ada_boost = AdaBoostClassifier(n_estimators = 200)
clf_ada_boost.fit(spam_train_data, spam_train_target)


# In[25]:


spam_test_target_predict=clf_ada_boost.predict(spam_test_data)
confusion_matrix(spam_test_target,spam_test_target_predict)


# In[26]:


report_ada = classification_report(spam_test_target,spam_test_target_predict)
print(f"Classification Report:\n{report_ada}")


# In[27]:


accuracy_score(spam_test_target,spam_test_target_predict)


# In[ ]:




