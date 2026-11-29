import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = load_wine()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#print(f"Train: {X_train.shape}, Test: {X_test.shape}")

def train_base_model():
    dt = DecisionTreeClassifier(random_state=42)
    rf = RandomForestClassifier(random_state=42)
    gb = GradientBoostingClassifier(random_state=42)

    models = {'Decision Tree': dt, 'Random Forest': rf, 'Gradient Boosting': gb}

    for name, model in models.items():
        model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name}: test accuracy = {acc:.3f}")

def research_parametrs_for_RF():
    n_estimators_list = [10, 50, 100, 200]
    max_depth_list = [3, 5, 10]
    rf_results = {}

    for n in n_estimators_list:
        for d in max_depth_list:
            rf = RandomForestClassifier(n_estimators=n, max_depth=d, random_state=42)

    rf.fit(X_train, y_train)

    acc = accuracy_score(y_test, rf.predict(X_test))
    rf_results[(n, d)] = acc

    df_rf = pd.DataFrame([(n, d, acc) for (n, d), acc in rf_results.items()],
                         columns=['n_estimators', 'max_depth', 'accuracy'])
    df_rf_pivot = df_rf.pivot(index='max_depth', columns='n_estimators', values='accuracy')

    print("Random Forest accuracy:")
    print(df_rf_pivot.round(3))

    return rf_results

def research_parametrs_for_GB():
    n_estimators_list = [10, 50, 100, 200]
    learning_rates = [0.01, 0.1, 1]
    gb_results = {}

    for n in n_estimators_list:
        for lr in learning_rates:
            gb = GradientBoostingClassifier(n_estimators=n, learning_rate=lr, random_state=42)

    gb.fit(X_train, y_train)

    acc = accuracy_score(y_test, gb.predict(X_test))
    gb_results[(n, lr)] = acc

    df_gb = pd.DataFrame([(n, lr, acc) for (n, lr), acc in gb_results.items()],
                         columns=['n_estimators', 'learning_rate', 'accuracy'])
    df_gb_pivot = df_gb.pivot(index='learning_rate', columns='n_estimators', values='accuracy')

    print("Gradient Boosting accuracy:")
    print(df_gb_pivot.round(3))

    return gb_results

def choice_models():
    rf_results = research_parametrs_for_RF()

    best_rf_params = max(rf_results, key=rf_results.get)
    best_rf = RandomForestClassifier(n_estimators=best_rf_params[0], max_depth=best_rf_params[1], random_state=42)

    gb_results = research_parametrs_for_GB()

    best_gb_params = max(gb_results, key=gb_results.get)
    best_gb = GradientBoostingClassifier(n_estimators=best_gb_params[0], learning_rate=best_gb_params[1],
                                         random_state=42)

    best_models = {
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest (best)': best_rf,
        'Gradient Boosting (best)': best_gb
    }

    print("\nСравнение лучших моделей:")
    for name, model in best_models.items():
        model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{name}:")
    print(f"Accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

def analyze_features_RF():
    rf_results = research_parametrs_for_RF()

    #  best_rf_params = max(rf_results, key=rf_results.get)
    best_rf = RandomForestClassifier(n_estimators=best_rf_params[0], max_depth=best_rf_params[1], random_state=42)
    best_rf.fit()
    importances = best_rf.feature_importances_
    feat_imp = pd.Series(importances, index=data.feature_names).sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    feat_imp.plot(kind='bar')
    plt.title('Важность признаков (Random Forest)')
    plt.ylabel('Importance')
    plt.savefig('./graphics/ensemble_methods/analyze_features_RF', dpi=300)
    plt.close()
