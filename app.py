from flask import Flask, render_template, request
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import os
import joblib

app = Flask(__name__)

# --------------------
# DATA & MODEL LOADING
# --------------------
csv_path = os.path.join(os.path.dirname(__file__), "diabetes.csv")
df = pd.read_csv(csv_path)
model_path = os.path.join(os.path.dirname(__file__), "diabetes_model.pkl")
accuracy_path = os.path.join(os.path.dirname(__file__), "model_accuracy.txt")
scaler_path = os.path.join(os.path.dirname(__file__), "scaler.pkl")

# Feature names in training order
feature_names = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                 "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# Function to clean and scale data
def preprocess_data(dataframe):
    df_clean = dataframe.copy()
    zero_columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_columns:
        df_clean[col] = df_clean[col].replace(0, df_clean[col].median())
    return df_clean

# Load or train model
if os.path.exists(model_path) and os.path.exists(accuracy_path) and os.path.exists(scaler_path):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(accuracy_path, "r") as f:
        accuracy = float(f.read())
else:
    # Preprocess and split
    df_clean = preprocess_data(df)
    X = df_clean[feature_names]
    y = df_clean["Outcome"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Train Random Forest
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Save model, accuracy, and scaler
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    with open(accuracy_path, "w") as f:
        f.write(str(accuracy))

# --------------------
# HOME PAGE (Prediction Form)
# --------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    alert_class = None

    if request.method == "POST":
        try:
            features = [
                float(request.form["Pregnancies"]),
                float(request.form["Glucose"]),
                float(request.form["BloodPressure"]),
                float(request.form["SkinThickness"]),
                float(request.form["Insulin"]),
                float(request.form["BMI"]),
                float(request.form["DiabetesPedigreeFunction"]),
                float(request.form["Age"])
            ]
            features_scaled = scaler.transform([features])
            pred = model.predict(features_scaled)[0]
            prob = model.predict_proba(features_scaled)[0][pred] * 100
            confidence = round(prob, 2)

            if pred == 1:
                prediction = f"Diabetic ({confidence}% confidence)"
                alert_class = "danger"
            else:
                prediction = f"Not Diabetic ({confidence}% confidence)"
                alert_class = "success"
        except ValueError:
            prediction = "Invalid input. Please enter numeric values."
            alert_class = "warning"

    return render_template("index.html", prediction=prediction, alert_class=alert_class)

# --------------------
# ANALYTICS PAGE
# --------------------
@app.route("/analytics")
def analytics():
    df_clean = preprocess_data(df)

    # Pie chart: Diabetic vs Non-Diabetic
    pie_data = df_clean["Outcome"].value_counts().reset_index()
    pie_data.columns = ["Outcome", "Count"]
    pie_fig = px.pie(pie_data, names="Outcome", values="Count",
                     color="Outcome", color_discrete_map={0: "green", 1: "red"},
                     title="Diabetic vs Non-Diabetic Distribution")
    pie_html = pie_fig.to_html(full_html=False)

    # Age group vs probability
    df_clean["AgeGroup"] = pd.cut(df_clean["Age"], bins=[20, 30, 40, 50, 60, 80],
                                  labels=["20-29", "30-39", "40-49", "50-59", "60+"])
    age_group_data = df_clean.groupby("AgeGroup")["Outcome"].mean().reset_index()
    bar_fig = px.bar(age_group_data, x="AgeGroup", y="Outcome",
                     title="Probability of Diabetes by Age Group",
                     labels={"Outcome": "Probability"})
    bar_html = bar_fig.to_html(full_html=False)

    # Feature importance chart from Random Forest
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    importance_fig = px.bar(importance_df, x="Feature", y="Importance",
                            title="Feature Importance (Random Forest)")
    importance_html = importance_fig.to_html(full_html=False)

    return render_template("analytics.html",
                           pie_html=pie_html,
                           bar_html=bar_html,
                           importance_html=importance_html)

# --------------------
# ABOUT PAGE
# --------------------
@app.route("/about")
def about():
    return render_template("about.html", accuracy=round(accuracy * 100, 2))

# --------------------
# RUN APP
# --------------------
if __name__ == "__main__":
    app.run(debug=True)
