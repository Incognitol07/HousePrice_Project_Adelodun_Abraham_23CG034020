import os
import joblib
import pandas as pd
from flask import Flask, render_template, request
import locale

app = Flask(__name__)

# Load Model
MODEL_PATH = "model/house_price_model.pkl"
model = None


def load_house_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        print("Model file not found. Ensure model is trained.")


load_house_model()


@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    if request.method == "POST":
        if not model:
            load_house_model()

        if model:
            try:
                # Features: OverallQual, GrLivArea, TotalBsmtSF, GarageCars, FullBath, YearBuilt
                overall_qual = int(request.form["overall_qual"])
                gr_liv_area = float(request.form["gr_liv_area"])
                total_bsmt_sf = float(request.form["total_bsmt_sf"])
                garage_cars = int(request.form["garage_cars"])
                full_bath = int(request.form["full_bath"])
                year_built = int(request.form["year_built"])

                # Create DataFrame
                feature_names = [
                    "OverallQual",
                    "GrLivArea",
                    "TotalBsmtSF",
                    "GarageCars",
                    "FullBath",
                    "YearBuilt",
                ]
                input_df = pd.DataFrame(
                    [
                        [
                            overall_qual,
                            gr_liv_area,
                            total_bsmt_sf,
                            garage_cars,
                            full_bath,
                            year_built,
                        ]
                    ],
                    columns=feature_names,
                )

                # Predict
                pred_price = model.predict(input_df)[0]

                # Format currency
                try:
                    locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
                    prediction_text = locale.currency(pred_price, grouping=True)
                except:
                    prediction_text = f"${pred_price:,.2f}"

            except Exception as e:
                prediction_text = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction_text)


if __name__ == "__main__":
    app.run(debug=True)
