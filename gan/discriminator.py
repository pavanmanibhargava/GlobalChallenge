from tensorflow.keras import layers, models

def build_discriminator():
    model = models.Sequential([
        layers.Conv2D(64,4,2,'same',input_shape=(64,64,1)),
        layers.LeakyReLU(0.2),
        layers.Conv2D(128,4,2,'same'),
        layers.LeakyReLU(0.2),
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid')
    ])
    return model
