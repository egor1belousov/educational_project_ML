from sklearn.preprocessing import LabelEncoder, StandardScaler, robust_scale, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import numpy as np
from dataset_analysis import dataset
import matplotlib.pyplot as plt
import seaborn as sns


new_dataset = dataset.copy()

def preparation():
    ohe()
    standard_num_features()


#One-Hot-Encoding
def ohe():
    new_dataset = dataset.copy()
    cat_cols = new_dataset.select_dtypes(include=['object', 'category', 'string']).columns

    cardinality_threshold = 25

    high_cardinality_cols = []
    low_cardinality_cols = []

    for col in cat_cols:
        n_unique = new_dataset[col].nunique()
        if n_unique > cardinality_threshold:
            high_cardinality_cols.append(col)
        else:
            low_cardinality_cols.append(col)

    ordinal_cols = ['Car_class']
    nominal_cols = [col for col in low_cardinality_cols if col not in ordinal_cols]

    new_dataset = new_dataset.drop(columns=high_cardinality_cols)
    le = LabelEncoder()
    new_dataset['Car_class'] = le.fit_transform(new_dataset['Car_class'].astype(str))

    #new_dataset = pd.get_dummies(new_dataset, columns=nominal_cols, drop_first=False)
    #new_dataset.to_csv('cars_dataset_encoded.csv', index=False)


#standardization of numerical features
def standard_num_features():
    #target variable
    X = new_dataset.drop('Price', axis=1)
    y = new_dataset['Price']
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns

    #use RobustScaler
    scaler = RobustScaler()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train_scaled = scaler.fit_transform(X_train[num_cols])
    X_test_scaled = scaler.transform(X_test[num_cols])

    dataset_for_train = pd.DataFrame(
        X_train_scaled,
        columns=num_cols,
        index=X_train.index
    )
    dataset_for_test = pd.DataFrame(
        X_test_scaled,
        columns=num_cols,
        index=X_test.index
    )

    return dataset_for_train, dataset_for_test


