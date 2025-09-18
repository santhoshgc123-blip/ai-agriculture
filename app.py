from flask import Flask, render_template, request
import pickle
import requests
import ee

# Initialize Earth Engine
ee.Initialize(project="croprecomm-472508")

# Load ML model
model = pickle.load(open("models/crop_recommendation.pkl", "rb"))

VC_API_KEY = "7G3SNDSNY7WJZMB7YJK7EUK7A"
app = Flask(__name__)

# Soil data from Earth Engine
def get_soil_data(lat, lon):
    point = ee.Geometry.Point(lon, lat)
    dataset = ee.Image("OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02")
    values = dataset.sample(point, 30).first().toDictionary().getInfo()
    return {
        "sand": values.get("b0", 0),
        "silt": values.get("b10", 0),
        "clay": values.get("b20", 0),
        "ph": values.get("b30", 6.5),
        "organic_carbon": values.get("b40", 1.0)
    }

# Weather data from Visual Crossing
def get_weather_data(lat, lon):
    url = f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/{lat},{lon}?unitGroup=metric&key={VC_API_KEY}&include=current"
    data = requests.get(url).json()
    current = data.get("currentConditions", {})
    return {
        "temperature": current.get("temp", 25),
        "humidity": current.get("humidity", 60),
        "rainfall": current.get("precip", 0)
    }

# Agronomic rules for acidic/low-rainfall soils
def rule_based_crops(soil, weather):
    crops = []
    if soil["ph"] < 5:
        crops.extend(["Rice", "Cassava", "Millets"])
    if weather["rainfall"] < 50:
        crops.extend(["Millets", "Sweet Potato", "Mothbeans"])
    if weather["temperature"] > 30:
        crops.extend(["Muskmelon", "Sorghum", "Cacti/Agave"])
    return list(set(crops))  # remove duplicates

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        lat = float(request.form["lat"])
        lon = float(request.form["lon"])

        soil = get_soil_data(lat, lon)
        weather = get_weather_data(lat, lon)

        # ML model features (7 features)
        features = [
            0,                  # N placeholder
            0,                  # P placeholder
            0,                  # K placeholder
            weather["temperature"],
            weather["humidity"],
            soil["ph"],         # pH
            weather["rainfall"]
        ]

        # Top 3 ML predicted crops
        probs = model.predict_proba([features])[0]
        classes = model.classes_
        crop_probs = list(zip(classes, probs))
        crop_probs.sort(key=lambda x: x[1], reverse=True)
        ml_crops = [crop for crop, prob in crop_probs[:3]]

        # Rule-based crops
        rule_crops = rule_based_crops(soil, weather)

        # Intersection: crops suggested by both ML and rules
        matched_crops = list(set(ml_crops) & set(rule_crops))

        # Show at most 3 crops
        final_crops = matched_crops[:3]
        if not final_crops:
            final_crops = ml_crops[:3]  # fallback to ML crops if no match

        prediction_text = "Recommended Crops: " + ", ".join(final_crops)

        return render_template(
            "index.html",
            prediction_text=prediction_text,
            soil_data=soil,
            weather_data=weather,
        )
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

