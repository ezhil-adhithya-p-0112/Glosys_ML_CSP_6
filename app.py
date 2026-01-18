from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/best_ecommerce_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    quantity = request.form["quantity"]
    unit_price = request.form["unit_price"]

    features = np.array([[float(quantity), float(unit_price)]])
    prediction = model.predict(features)[0]

    if prediction == 1:
        result = "High Value Customer"
        label = "high"
    else:
        result = "Low Value Customer"
        label = "low"

    return render_template(
        "index.html",
        prediction_text=result,
        label=label,
        quantity=quantity,
        unit_price=unit_price
    )

if __name__ == "__main__":
    app.run(debug=True)
