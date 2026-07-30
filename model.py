import joblib
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

# Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- Manual Search ----------------
best_score = 0

for C in [1, 10, 20]:
    for kernel in ["linear", "rbf"]:
        svm = SVC(C=C, kernel=kernel)
        svm.fit(X_train, y_train)

        score = accuracy_score(y_test, svm.predict(X_test))
        print(f"Manual Search -> C={C}, Kernel={kernel}, Accuracy={score:.4f}")

        if score > best_score:
            best_score = score

print("\nManual Search Best Accuracy:", best_score)

# ---------------- Grid Search ----------------
param_grid = {
    "C": [1, 10, 20],
    "kernel": ["linear", "rbf"]
}

grid = GridSearchCV(SVC(), param_grid, cv=5)
grid.fit(X_train, y_train)

grid_acc = accuracy_score(y_test, grid.predict(X_test))

print("\nGrid Search Best Parameters:", grid.best_params_)
print("Grid Search Accuracy:", grid_acc)

# ---------------- Random Search ----------------
random = RandomizedSearchCV(
    SVC(),
    param_distributions=param_grid,
    n_iter=5,
    cv=5,
    random_state=42
)

random.fit(X_train, y_train)

random_acc = accuracy_score(y_test, random.predict(X_test))

print("\nRandom Search Best Parameters:", random.best_params_)
print("Random Search Accuracy:", random_acc)

# ---------------- Random Forest ----------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

# ---------------- AdaBoost ----------------
ada = AdaBoostClassifier(n_estimators=100, random_state=42)
ada.fit(X_train, y_train)
ada_acc = accuracy_score(y_test, ada.predict(X_test))

# ---------------- Gradient Boosting ----------------
gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)
gb.fit(X_train, y_train)
gb_acc = accuracy_score(y_test, gb.predict(X_test))

# ---------------- XGBoost ----------------
xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    use_label_encoder=False,
    eval_metric="mlogloss"
)

xgb.fit(X_train, y_train)
xgb_acc = accuracy_score(y_test, xgb.predict(X_test))

# ---------------- Comparison ----------------
comparison = pd.DataFrame({
    "Model": [
        "Manual Search SVM",
        "Grid Search SVM",
        "Random Search SVM",
        "Random Forest",
        "AdaBoost",
        "Gradient Boosting",
        "XGBoost"
    ],
    "Accuracy": [
        best_score,
        grid_acc,
        random_acc,
        rf_acc,
        ada_acc,
        gb_acc,
        xgb_acc
    ]
})

print("\nModel Comparison")
print(comparison)

# Save Best Model
joblib.dump(grid.best_estimator_, "best_model.pkl")

print("\nBest model saved as best_model.pkl")