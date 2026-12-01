import pandas as pd
import warnings
from flask import Flask, render_template, request, redirect, session
import sqlite3
import matplotlib
matplotlib.use('Agg')   
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

warnings.filterwarnings("ignore")
app = Flask(__name__)
app.secret_key = "heart123"

try:

    db = sqlite3.connect("heart.db", check_same_thread=False)

    db.row_factory = sqlite3.Row

    cursor = db.cursor()

    print("✅ SQLite Connected")

except Exception as e:

    print("❌ Database Error:", e)

    exit()

cursor.execute("""
CREATE TABLE IF NOT EXISTS patients (

    patient_id TEXT PRIMARY KEY,
    patient_name TEXT,
    age INTEGER,
    sex TEXT,
    cp TEXT,
    trestbps INTEGER,
    chol INTEGER,
    fbs TEXT,
    restecg TEXT,
    thalach INTEGER,
    exang TEXT,
    oldpeak REAL,
    slope TEXT,
    ca INTEGER,
    thal TEXT

)
""")

db.commit()



# -----------------------------
# Load dataset
# -----------------------------

data = pd.read_csv("heart_disease_dataset_350.csv")

X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Train models
# -----------------------------

models = {
"Logistic Regression": LogisticRegression(max_iter=2000),
"Decision Tree": DecisionTreeClassifier(),
"Random Forest": RandomForestClassifier(),
"SVM": SVC(probability=True),
"KNN": KNeighborsClassifier(),
"Naive Bayes": GaussianNB(),
"Neural Network": MLPClassifier(max_iter=2000)
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = round(accuracy_score(y_test, pred)*100,2)
    prec = round(precision_score(y_test, pred)*100,2)
    rec = round(recall_score(y_test, pred)*100,2)
    f1 = round(f1_score(y_test, pred)*100,2)

    results.append([name, acc, prec, rec, f1])

metrics_df = pd.DataFrame(
results,
columns=["Algorithm","Accuracy","Precision","Recall","F1"]
)

best_algo = metrics_df.loc[
metrics_df["Accuracy"].idxmax()
]["Algorithm"]

model = models[best_algo]
model.fit(X_train, y_train)

# -----------------------------
# Login
# -----------------------------

@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "admin123":

            session["admin"] = True

            return redirect("/")

        else:

            return render_template(
                "login.html",
                error="Invalid Username or Password"
            )

    return render_template("login.html")

# -----------------------------
# Logout
# -----------------------------

@app.route("/logout")
def logout():

    session.pop("admin", None)

    return redirect("/login")

@app.route("/", methods=["GET","POST"])
def home():
    if "admin" not in session:
        return redirect("/login")
    patient = {}

    if request.method=="POST":

        pid = request.form.get("patient_id")

        cursor.execute(
            "SELECT * FROM patients WHERE patient_id=?",
            (pid,)
        )

        data = cursor.fetchone()

        if data:
            patient = dict(data)
        else:
            # keep the entered ID if not found
            patient = {"patient_id": pid}

    return render_template("index.html", patient=patient)

# -----------------------------
# Prediction
# -----------------------------

@app.route("/predict",methods=["POST"])
def predict():

    patient_id = request.form["patient_id"]
    name = request.form["patient_name"]

    age = request.form["age"]
    sex = request.form["sex"]
    cp = request.form["cp"]
    trestbps = request.form["trestbps"]
    chol = request.form["chol"]
    fbs = request.form["fbs"]
    restecg = request.form["restecg"]
    thalach = request.form["thalach"]
    exang = request.form["exang"]
    oldpeak = request.form["oldpeak"]
    slope = request.form["slope"]
    ca = request.form["ca"]
    thal = request.form["thal"]

    patient=[[float(age),float(sex),float(cp),float(trestbps),
              float(chol),float(fbs),float(restecg),
              float(thalach),float(exang),float(oldpeak),
              float(slope),float(ca),float(thal)]]

    prediction=model.predict(patient)

    prob=model.predict_proba(patient)[0][1]

    risk=round(prob*100,2)

    result="No Heart Disease" if prediction[0]==0 else "Heart Disease Detected"

    # -----------------------------
    # Save Patient
    # -----------------------------

    cursor.execute(
    "SELECT * FROM patients WHERE patient_id=?",
    (patient_id,)
    )

    existing = cursor.fetchone()

    if existing:

        cursor.execute("""

        UPDATE patients SET

        patient_name=?,
        age=?,
        sex=?,
        cp=?,
        trestbps=?,
        chol=?,
        fbs=?,
        restecg=?,
        thalach=?,
        exang=?,
        oldpeak=?,
        slope=?,
        ca=?,
        thal=?

        WHERE patient_id=?

        """,

        (

        name,age,sex,cp,trestbps,chol,
        fbs,restecg,thalach,exang,
        oldpeak,slope,ca,thal,

        patient_id

        ))

    else:

        cursor.execute("""

        INSERT INTO patients VALUES
        (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)

        """,

        (

        patient_id,name,age,sex,cp,
        trestbps,chol,fbs,restecg,
        thalach,exang,oldpeak,
        slope,ca,thal

        ))

    db.commit()

        # Create static folder if not exists
    if not os.path.exists("static"):
            os.makedirs("static")
    # Ensure static folder exists
    os.makedirs("static", exist_ok=True)

    def plot_graph(metric, filename):

            plt.figure(figsize=(4,3))   # better size
            metrics_df["Algorithm"] = [
            "LogReg", "DT", "RF", "SVM", "KNN", "NB", "MLP"
            ]
            plt.bar(metrics_df["Algorithm"], metrics_df[metric])

            plt.title(metric)
            plt.xticks(rotation=45, ha='right')

            plt.tight_layout()

            filepath = os.path.join(app.root_path, "static", filename)
            plt.savefig(filepath)

            plt.close()

        # Generate all graphs
    plot_graph("Accuracy", "accuracy.png")
    plot_graph("Precision", "precision.png")
    plot_graph("Recall", "recall.png")
    plot_graph("F1", "f1.png")
    return render_template(
        "result.html",
        result=result,
        risk=risk,
        best_algo=best_algo,
        table=metrics_df.to_html(index=False)
        )

if __name__== "__main__":
    import webbrowser
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True)