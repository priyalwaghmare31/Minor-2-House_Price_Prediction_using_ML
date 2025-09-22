from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
import os

app = Flask(__name__)
CORS(app)

# Load model
model_path = os.path.join(os.path.dirname(__file__), '..', 'notebook', 'house_price_model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), '..', 'notebook', 'scaler.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)

def encode_yes_no(val):
    return 1 if val == 'yes' else 0

def encode_furnishing(val):
    if val == 'furnished':
        return [0, 0]
    elif val == 'semi-furnished':
        return [1, 0]
    else:
        return [0, 1]  # unfurnished

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data:
        return jsonify({'error': 'No input data provided'}), 400

    try:
        # Extract inputs directly as per model input order
        def encode_yes_no(val):
            return 1 if val == 'yes' else 0

        def encode_furnishing(val):
            if val == 'furnished':
                return [0, 0]
            elif val == 'semi-furnished':
                return [1, 0]
            else:
                return [0, 1]  # unfurnished

        input_features = [
            data.get('area', 1500),
            data.get('bedrooms', 3),
            data.get('bathrooms', 2),
            data.get('stories', 1),
            encode_yes_no(data.get('mainroad', 'yes')),
            encode_yes_no(data.get('guestroom', 'no')),
            encode_yes_no(data.get('basement', 'no')),
            encode_yes_no(data.get('hotwaterheating', 'no')),
            encode_yes_no(data.get('airconditioning', 'no')),
            data.get('parking', 0),
            encode_yes_no(data.get('prefarea', 'no')),
        ] + encode_furnishing(data.get('furnishingstatus', 'unfurnished'))

        model_input = np.array(input_features).reshape(1, -1)
        model_input_scaled = scaler.transform(model_input)
        prediction = model.predict(model_input_scaled)[0]
        return jsonify({'predicted_price': float(prediction)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
