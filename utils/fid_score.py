from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
import numpy as np, cv2, os
from scipy.linalg import sqrtm

def load_images(path):
    imgs = []
    for f in os.listdir(path):
        img = cv2.imread(os.path.join(path, f))
        img = cv2.resize(img,(299,299))
        imgs.append(img)
    return np.array(imgs)

def fid(real, fake):
    model = InceptionV3(include_top=False, pooling='avg', input_shape=(299,299,3))

    act1 = model.predict(preprocess_input(real))
    act2 = model.predict(preprocess_input(fake))

    mu1, mu2 = act1.mean(0), act2.mean(0)
    sigma1, sigma2 = np.cov(act1,rowvar=False), np.cov(act2,rowvar=False)

    ssd = np.sum((mu1-mu2)**2)
    covmean = sqrtm(sigma1.dot(sigma2))

    return ssd + np.trace(sigma1 + sigma2 - 2*covmean)

real = load_images("../data/Training/glioma")
fake = load_images("../outputs/generated")

print("FID:", fid(real,fake))