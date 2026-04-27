from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
cv = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        review = request.form["review"]
        data = cv.transform([review])
        result = model.predict(data)[0]

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)