"""
Pitch Perfect: Exploratory Analysis and Performance Prediction Using IPL Data
--------------------------------------------------------------------------
End-to-end pipeline: data loading -> cleaning -> feature engineering ->
EDA -> model training (Random Forest) -> evaluation -> sample prediction.

Expected input files (place in ../data/):
    - matches.csv
    - deliveries.csv

Dataset source: IPL Complete Dataset 2008-2023 (Kaggle)
https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, f1_score

DATA_DIR = "../data"
OUTPUT_DIR = "../outputs"


def load_data():
    """Load matches and deliveries datasets."""
    print("Loading IPL datasets...")
    matches = pd.read_csv(f"{DATA_DIR}/matches.csv")
    deliveries = pd.read_csv(f"{DATA_DIR}/deliveries.csv")
    print(f"matches.csv loaded successfully ({matches.shape[0]} rows, {matches.shape[1]} columns)")
    print(f"deliveries.csv loaded successfully ({deliveries.shape[0]} rows, {deliveries.shape[1]} columns)")
    return matches, deliveries


def clean_data(matches, deliveries):
    """Handle nulls and standardise player/team names."""
    matches = matches.dropna(subset=["winner", "toss_winner", "toss_decision"])
    deliveries["batsman_runs"] = deliveries["batsman_runs"].fillna(0)
    deliveries["batsman"] = deliveries["batsman"].str.strip()
    deliveries["bowler"] = deliveries["bowler"].str.strip()
    print("Null values handled, player names standardized.")
    print("Data preprocessing completed.\n")
    return matches, deliveries


def run_eda(matches, deliveries):
    """Generate key exploratory visualisations and print top performers."""
    # Top run scorers
    top_batsmen = (
        deliveries.groupby("batsman")["batsman_runs"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    print("Top 5 Run Scorers (All-Time)")
    print("-" * 30)
    for i, (name, runs) in enumerate(top_batsmen.head(5).items(), start=1):
        print(f"{i}. {name:<20}: {runs} runs")

    top_batsmen.plot(kind="bar", color="steelblue", figsize=(10, 5))
    plt.title("Top 10 IPL Run Scorers (All-Time)")
    plt.xlabel("Batsman")
    plt.ylabel("Total Runs")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/top_batsmen.png", dpi=150)
    plt.close()

    # Top wicket takers
    wickets = deliveries[deliveries["is_wicket"] == 1]
    top_bowlers = wickets.groupby("bowler")["is_wicket"].sum().sort_values(ascending=False).head(10)
    print("\nTop 5 Wicket Takers (All-Time)")
    print("-" * 32)
    for i, (name, w) in enumerate(top_bowlers.head(5).items(), start=1):
        print(f"{i}. {name:<20}: {w} wickets")

    top_bowlers.plot(kind="bar", color="indianred", figsize=(10, 5))
    plt.title("Top 10 IPL Wicket Takers (All-Time)")
    plt.xlabel("Bowler")
    plt.ylabel("Total Wickets")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/top_bowlers.png", dpi=150)
    plt.close()

    # Team win percentage
    win_counts = matches["winner"].value_counts()
    win_counts.plot(kind="bar", color="seagreen", figsize=(10, 5))
    plt.title("Total Wins by Team (All-Time)")
    plt.xlabel("Team")
    plt.ylabel("Wins")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/team_wins.png", dpi=150)
    plt.close()

    # Toss decision pie chart
    matches["toss_decision"].value_counts().plot(kind="pie", autopct="%1.1f%%", figsize=(6, 6))
    plt.title("Toss Decision Split")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/toss_decision.png", dpi=150)
    plt.close()

    print("\nGenerated Charts:")
    print("[x] Team Win Percentage Bar Chart")
    print("[x] Top Batsmen & Bowlers Bar Charts")
    print("[x] Toss Decision Pie Chart\n")


def engineer_features(matches):
    """Create model-ready features."""
    matches = matches.copy()
    matches["toss_win_flag"] = (matches["toss_winner"] == matches["team1"]).astype(int)
    matches["team1_win"] = (matches["winner"] == matches["team1"]).astype(int)
    matches["toss_decision_enc"] = (matches["toss_decision"] == "bat").astype(int)

    # Historical team win rate (expanding, to avoid leakage)
    team1_win_rate = matches.groupby("team1")["team1_win"].transform(
        lambda x: x.shift().expanding().mean()
    )
    matches["team1_win_rate"] = team1_win_rate.fillna(0.5)

    return matches


def train_models(matches):
    """Train Logistic Regression, Decision Tree, and Random Forest; compare results."""
    features = ["toss_win_flag", "toss_decision_enc", "team1_win_rate"]
    X = matches[features].dropna()
    y = matches.loc[X.index, "team1_win"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}

    # Logistic Regression (baseline)
    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train, y_train)
    results["Logistic Regression"] = evaluate(log_reg, X_train, y_train, X_test, y_test)

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    results["Decision Tree"] = evaluate(dt, X_train, y_train, X_test, y_test)

    # Random Forest + GridSearchCV
    print("Training Random Forest Classifier...")
    param_grid = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, None]}
    rf = RandomForestClassifier(random_state=42)
    grid = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy")
    grid.fit(X_train, y_train)
    best_rf = grid.best_estimator_

    cv_scores = cross_val_score(best_rf, X_train, y_train, cv=5)
    print(f"Best Parameters: {grid.best_params_}")

    y_pred = best_rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.1%}")
    print(f"Cross-Validation Score: {cv_scores.mean():.1%}")
    print(classification_report(y_test, y_pred))
    print("Model evaluation completed successfully.\n")

    results["Random Forest (Best)"] = {"accuracy": acc, "f1": f1}
    return best_rf, results, features


def evaluate(model, X_train, y_train, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "train_accuracy": model.score(X_train, y_train),
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }


def sample_prediction(model, features):
    """Demo prediction for a hypothetical MI vs CSK match."""
    sample = pd.DataFrame(
        [{"toss_win_flag": 1, "toss_decision_enc": 0, "team1_win_rate": 0.58}],
        columns=features,
    )
    pred = model.predict(sample)[0]
    proba = model.predict_proba(sample)[0].max()
    print("Input: MI vs CSK | MI won toss | chose to field")
    print(f"Predicted Winner: {'Team 1 (MI)' if pred == 1 else 'Team 2 (CSK)'}")
    print(f"Confidence Score: {proba:.2f}")


def main():
    matches, deliveries = load_data()
    matches, deliveries = clean_data(matches, deliveries)
    run_eda(matches, deliveries)
    matches = engineer_features(matches)
    model, results, features = train_models(matches)
    sample_prediction(model, features)


if __name__ == "__main__":
    main()
