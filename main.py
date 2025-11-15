import numpy as np
import pandas as pd

from sklearn import datasets
from sklearn.datasets import load_breast_cancer
df = load_breast_cancer()
x = df.data
y = df.target
data = pd.DataFrame(df.data)
data.columns = df.feature_names
data["iscancer"] = df.target
data.info()

y = data["iscancer"]
data.drop("iscancer",axis=1,inplace=True)
x = data
print(x)

from sklearn.model_selection import train_test_split
from sklearn import svm

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=5)
model = svm.SVC(kernel="linear") #"rbf","poly","sigmoid","non-linear"
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

from sklearn.metrics import classification_report

report = classification_report(y_pred,y_test)
print(report)