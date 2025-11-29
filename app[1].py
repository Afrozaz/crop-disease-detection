from flask import Flask, request
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model("crop_model.h5")
class_names = ["healthy","diseased"]

@app.route('/', methods=['GET','POST'])
def upload():
    if request.method == 'POST':
        file = request.files['file']
        img = Image.open(file).resize((128,128))
        arr = np.array(img)/255.0
        arr = arr.reshape(1,128,128,3)
        pred = model.predict(arr)[0]
        result = class_names[np.argmax(pred)]
        return f"Prediction: {result}"
    return '''
    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="file">
        <button type="submit">Predict</button>
    </form>
    '''

if __name__ == "__main__":
    app.run()
