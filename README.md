# diabetes-prediction-app# 🩺 Diabetes Prediction Web Application

An interactive Flask web application that predicts whether a person is diabetic based on medical attributes,  
using a **Random Forest Classifier** trained on the **Pima Indians Diabetes Dataset** from Kaggle.

---

## 📌 Features
- **Machine Learning**
  - Random Forest Classifier with Scikit-learn.
  - Preprocessing: zero-value replacement for medical measurements.
  - Feature scaling with StandardScaler.
  - Hyperparameter tuning for improved performance.
  - Model persistence with joblib (fast startup).
  - Confidence percentage in predictions.
  - Feature importance visualization.

- **UI / UX**
  - Responsive design using Bootstrap.
  - Navbar with Home, Analytics, About pages.
  - Color-coded prediction results.
  - Form validation for realistic input ranges.

- **Analytics Dashboard**
  - 📊 Pie chart: Diabetic vs Non-Diabetic distribution.
  - 📈 Age group vs probability of diabetes.
  - 🧮 Feature importance chart.

---

## 🧠 Dataset
**Pima Indians Diabetes Dataset**  
- Source: [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)  
- Features:
  - Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age
- Target:
  - Outcome (0 = Not Diabetic, 1 = Diabetic)

---

## 🚀 Installation & Running Locally

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/diabetes-prediction-app.git
cd diabetes-prediction-app




##create virtual environment

python -m venv venv
# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate





---

### **Next Steps**
1. Copy the above text into a file named `README.md` in your project folder.  
2. Commit & push it to GitHub:
   ```bash
   git add README.md
   git commit -m "Added README file"
   git push
