import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report


"""data = pd.read_csv('cars_dataset.csv')

X = data.drop('Price', axis=1)
y = data['Price']
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
X = X[num_cols]"""

data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names
target_names = data.target_names
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#print(f"Train: {X_train.shape}, Test: {X_test.shape}")

def train_base_tree():
    tree = DecisionTreeClassifier(random_state=42)
    tree.fit(X_train, y_train)
    y_train_pred = tree.predict(X_train)
    y_test_pred = tree.predict(X_test)
    print(f"Train accuracy: {accuracy_score(y_train, y_train_pred):.3f}")
    print(f"Test accuracy: {accuracy_score(y_test, y_test_pred):.3f}")

def change_depth():
    depths = range(1, 21)
    train_acc = []
    test_acc = []

    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=42)

        dt.fit(X_train, y_train)

        train_acc.append(accuracy_score(y_train, dt.predict(X_train)))
        test_acc.append(accuracy_score(y_test, dt.predict(X_test)))

    plt.figure(figsize=(10, 6))
    plt.plot(depths, train_acc, label='Train accuracy', marker='o')
    plt.plot(depths, test_acc, label='Test accuracy', marker='s')
    plt.xlabel('max_depth')
    plt.ylabel('Accuracy')
    plt.title('Зависимость accuracy от глубины')
    plt.legend()
    plt.grid(True)
    plt.savefig('./graphics/decision_tree/depending_depths_to_accuracy', dpi=300)
    plt.close()

    best_depth = depths[np.argmax(test_acc)]
    print(f"Лучшая глубина: {best_depth} с test accuracy = {max(test_acc):.3f}")

    return train_acc, test_acc, depths

def draw_tree():
    dt_vis = DecisionTreeClassifier(max_depth=3, random_state=42)
    dt_vis.fit(X_train, y_train)
    plt.figure(figsize=(20, 10))
    plot_tree(dt_vis, feature_names=feature_names, class_names=target_names, filled=True)
    plt.title('Дерево решений (max_depth=3)')
    plt.savefig('./graphics/decision_tree/tree_with_MaxDepth3', dpi=300)
    plt.close()

def find_importances():
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_train, y_train)

    importances = tree.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    feat_imp.head(10).plot(kind='bar')
    plt.title('10 наиболее важных признаков')
    plt.ylabel('Важность')
    plt.savefig('./graphics/decision_tree/top10_importances', dpi=300)
    plt.close()

    print("Топ-5 признаков:")
    print(feat_imp.head(5))

def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return -np.sum(probs * np.log2(probs + 1e-9))

def comparison_entropy_and_gini():
    tree_gini = DecisionTreeClassifier(criterion='gini', random_state=42)
    tree_entropy = DecisionTreeClassifier(criterion='entropy', random_state=42)

    tree_gini.fit(X_train, y_train)
    tree_entropy.fit(X_train, y_train)

    acc_gini = accuracy_score(y_test, tree_gini.predict(X_test))
    acc_entropy = accuracy_score(y_test, tree_entropy.predict(X_test))

    print(f"Gini test accuracy: {acc_gini:.3f}")
    print(f"Entropy test accuracy: {acc_entropy:.3f}")
    print("Разница:", acc_entropy - acc_gini)

def analyze_overfit():
    train_acc, test_acc, depths = change_depth()

    overfit = np.array(train_acc) - np.array(test_acc)

    plt.figure(figsize=(10, 6))
    plt.plot(depths, overfit, marker='o')
    plt.xlabel('max_depth')
    plt.ylabel('Разница (train - test)')
    plt.title('Переобучение в зависимости от глубины')
    plt.grid(True)
    plt.savefig('./graphics/decision_tree/analyze_overfit', dpi=300)
    plt.close()

    print("Максимальная разница при глубине:", depths[np.argmax(overfit)])

