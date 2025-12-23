from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model/traffic_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    hour = int(request.form['hour'])
    day = int(request.form['day'])
    weather = int(request.form['weather'])
    temp = float(request.form['temp'])

    prediction = model.predict([[hour, day, weather, temp]])
    traffic = int(prediction[0])

    return render_template("result.html", traffic=traffic)

if __name__ == "__main__":
    app.run(debug=True)
