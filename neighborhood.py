import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

from training import standard_num_features
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

def cosinus_similarity(a, b):
    if np.sqrt(np.sum(a**2)) * np.sqrt(np.sum(b**2)) == 0:
        return 0
    else:
        return (a @ b)/(np.sqrt(np.sum(a**2)) * np.sqrt(np.sum(b**2)))


def knn(index=970, metric='euclidean', n=5):
    dataset_for_train, dataset_for_test = standard_num_features()

    return sorted([
        [
            index_2,
            cosinus_similarity(
                dataset_for_train.iloc[index, :].to_numpy(),
                dataset_for_train.iloc[index_2, :].to_numpy()
            )
        ]
        for index_2 in range(len(dataset_for_train))
        if index_2 != index
    ], key=lambda x: x[1])[:n]

def choice_k():
    dataset = pd.read_csv('cars_dataset.csv')

    X = dataset.drop('Price', axis=1)
    y = dataset['Price']
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    X = X[num_cols]

    best_k, r2, cv_scores = None, -float('inf'), list()
    for k in range(1,31):

        model = KNeighborsRegressor(n_neighbors=k)
        kfold_cv = KFold(n_splits=5, shuffle=True, random_state=0)
        scores = cross_val_score(model, X, y, cv=kfold_cv, scoring='r2')
        #print(f'{k}: Среднее R2 = {scores.mean():.3f}, относительное стандартное отклонение: {(scores.std() / abs(scores.mean())) * 100:.2f}%')
        cv_scores.append(scores.mean())
        if scores.mean() > r2:
            r2 = scores.mean()
            best_k = k

        model.fit(X, y)

    #draw
    k_values = range(1,31)
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, cv_scores, marker='o', linestyle='-', color='b', label='Кросс-валидация (Validation)')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.title('Зависимость Accuracy от гиперпараметра k')
    plt.xlabel('Количество соседей (k)')
    plt.ylabel('Accuracy')
    plt.xticks(k_values)
    plt.legend()
    plt.savefig('./graphics/neighbors/depending_k_to_accuracy', dpi=300)
    plt.close()

    #print(best_k)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    final_model = KNeighborsRegressor(n_neighbors=best_k)
    final_model.fit(X_train,y_train)
    y_pred_test = final_model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred_test)
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred_test)

    print(f'MAE  (средняя абсолютная ошибка): {mae:.2f}')
    print(f'MSE  (среднеквадратичная ошибка): {mse:.2f}')
    print(f'RMSE (корень из MSE):             {rmse:.2f}')
    print(f'R²   (коэффициент детерминации):  {r2:.4f}')

def knn_diff_metrics():
    dataset = pd.read_csv('cars_dataset.csv')

    X = dataset.drop('Price', axis=1)
    y = dataset['Price']
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    X = X[num_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    for metric in ['minkowski', 'manhattan', 'cosine']:

        model = KNeighborsRegressor(n_neighbors=5, metric=metric)
        kfold_cv = KFold(n_splits=5, shuffle=True, random_state=0)
        scores = cross_val_score(model, X_train, y_train, cv=kfold_cv, scoring='r2')

        print(f'{metric}: {scores}, mean = {scores.mean():.3f}')

        model.fit(X,y)

def grid():
    dataset = pd.read_csv('cars_dataset.csv')

    X = dataset.drop('Price', axis=1)
    y = dataset['Price']
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns
    X = X[num_cols]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = KNeighborsRegressor(n_neighbors=5)
    param_grid = {
        "n_neighbors": range(1,31),
        "metric": ['minkowski', 'manhattan', 'cosine'],
        'weights': ['uniform', 'distance'],
    }

    kfold_cv = KFold(n_splits=5, shuffle=True, random_state=0)
    grid = GridSearchCV(
        model, param_grid,
        scoring='r2',
        cv=kfold_cv,
        #n_jobs=-1,
        refit=True,
        return_train_score=True,
    )

    grid.fit(X_train, y_train)

    print(f"Best parameters: {grid.best_params_}")
    print(f"CV r2: {round(grid.best_score_, 4)}")
    print("Test r2:", round(grid.score(X_test, y_test), 4))