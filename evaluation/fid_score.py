import numpy as np
import os
import cv2
import matplotlib.pyplot as plt

# ===============================
# LOAD IMAGES (FAST VERSION)
# ===============================
def load_images(path, max_images=50):
    images = []
    count = 0

    for root, dirs, files in os.walk(path):
        for file in files:
            img_path = os.path.join(root, file)

            img = cv2.imread(img_path)
            if img is None:
                continue

            # ⚡ Reduce size for speed
            img = cv2.resize(img, (32, 32))
            images.append(img)

            count += 1
            if count >= max_images:
                return np.array(images).astype('float32')

    return np.array(images).astype('float32')

# ===============================
# FAST FID CALCULATION
# ===============================
def calculate_fid(real, fake):
    real = real.reshape(real.shape[0], -1)
    fake = fake.reshape(fake.shape[0], -1)

    mu1 = real.mean(axis=0)
    mu2 = fake.mean(axis=0)

    sigma1 = np.cov(real, rowvar=False)
    sigma2 = np.cov(fake, rowvar=False)

    # ⚡ Fast approximation (skip sqrtm)
    ssdiff = np.sum((mu1 - mu2) ** 2)
    fid = ssdiff + np.trace(sigma1 + sigma2)

    return fid

# ===============================
# PATHS (AUTO DETECT)
# ===============================
base_path = os.path.dirname(os.path.dirname(__file__))

real_path = os.path.join(base_path, "data", "Training")
fake_path = os.path.join(base_path, "outputs", "generated")

# ===============================
# LOAD DATA
# ===============================
print("📥 Loading real images...")
real_images = load_images(real_path)

print("📥 Loading generated images...")
fake_images = load_images(fake_path)

# ===============================
# SAFETY CHECK
# ===============================
if len(real_images) == 0:
    print("❌ ERROR: No real images found!")
    exit()

if len(fake_images) == 0:
    print("❌ ERROR: No generated images found!")
    print("👉 Run GAN first: python -m gan.train_gan")
    exit()

print(f"✅ Loaded {len(real_images)} real images")
print(f"✅ Loaded {len(fake_images)} generated images")

# ===============================
# CALCULATE SCORES
# ===============================
fid_score = calculate_fid(real_images, fake_images)

# Simple FS score (diversity)
fs_score = np.var(fake_images)

print("\n📊 RESULTS")
print("FID Score:", fid_score)
print("FS Score:", fs_score)

# ===============================
# SAVE PLOT
# ===============================
plot_path = os.path.join(base_path, "outputs", "plots")
os.makedirs(plot_path, exist_ok=True)

plt.figure()
plt.bar(["FID", "FS"], [fid_score, fs_score])
plt.title("FID vs FS Score")

# Add values on bars
for i, v in enumerate([fid_score, fs_score]):
    plt.text(i, v, f"{v:.2f}", ha='center')

plt.savefig(os.path.join(plot_path, "fid_fs.png"))
plt.close()

print("📊 Plot saved at outputs/plots/fid_fs.png")