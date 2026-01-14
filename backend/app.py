from flask import Flask, request, jsonify
import pickle
import numpy as np
from flask_cors import CORS

# Initialize Flask app
app = Flask(__name__)
CORS(app)   # Allow frontend to connect

# Load trained model
with open("house_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler if used
# with open("scaler.pkl", "rb") as f:
#     scaler = pickle.load(f)

@app.route("/")
def home():
    return "House Price Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Extract inputs in correct order
        avg_income = float(data["avg_area_income"])
        house_age = float(data["avg_area_house_age"])
        rooms = float(data["avg_area_number_of_rooms"])
        bedrooms = float(data["avg_area_number_of_bedrooms"])
        population = float(data["area_population"])

        # Convert to numpy array
        input_data = np.array([[avg_income, house_age, rooms, bedrooms, population]])

        # Scale input if scaler was used
        # input_data = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_data)[0]

        return jsonify({
            "predicted_price": round(float(prediction), 2)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })

if __name__ == "__main__":
    app.run(debug=True)
