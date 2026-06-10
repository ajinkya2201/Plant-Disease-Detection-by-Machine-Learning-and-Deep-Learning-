from flask import Flask, render_template, request
import os
import pickle
from model import extract_features, predict_image

app = Flask(__name__)

with open("trained_model.pkl", "rb") as f:
    theta = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    mean, stds = pickle.load(f)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probability = None
    image_path = None
    message = None

    if request.method == "POST":

        image = request.files["image"]

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            image.filename
        )

        image.save(filepath)
        image_path = filepath

        features = extract_features(filepath)

        if features is None:
            result = "Invalid Leaf Image"
            message = "Please upload a clear image containing a leaf."

        else:
            result, probability = predict_image(
                features,
                theta,
                mean,
                stds
            )

        if result == "Healthy":
            message = """
            The leaf appears healthy. Continue regular watering,
            proper sunlight exposure, and routine monitoring to
            maintain plant health.
            """
        elif result == "Unhealthy":
            message = """
            The leaf shows signs of disease. Remove affected leaves,
            avoid overwatering, improve air circulation, and consult
            appropriate fungicide or pesticide recommendations.
            """

       

    return render_template(
        "index.html",
        result=result,
        probability=probability,
        image_path=image_path,
        message = message
    )


if __name__ == "__main__":
    app.run(debug=True)