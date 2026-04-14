import numpy as np
import cv2
from tensorflow.keras.models import load_model

gen = load_model("../outputs/models/generator.h5")

for i in range(500):
    noise = np.random.normal(0,1,(1,100))
    img = gen.predict(noise)[0]
    img = ((img + 1)*127.5).astype('uint8')

    cv2.imwrite(f"../outputs/generated/fake_{i}.png", img)