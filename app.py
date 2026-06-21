from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("model/fraud_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')



@app.route('/prediction', methods=['GET', 'POST'])
def prediction():

    result = None

    if request.method == 'POST':

        amount = float(request.form['amount'])

        features = np.zeros(30)

        features[29] = amount

        pred = model.predict([features])[0]

        if pred == 1:
            result = "⚠ Fraudulent Transaction Detected"
        else:
            result = "✅ Legitimate Transaction"

    return render_template(
        'prediction.html',
        prediction=result
    )

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == "__main__":
    app.run(debug=True)
    