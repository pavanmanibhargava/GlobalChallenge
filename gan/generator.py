from tensorflow.keras import layers, models

def build_generator(latent_dim=100):
    model = models.Sequential([
        layers.Dense(8*8*256, input_dim=latent_dim),
        layers.Reshape((8,8,256)),
        layers.BatchNormalization(),
        layers.Conv2DTranspose(128,4,2,'same',activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2DTranspose(64,4,2,'same',activation='relu'),
        layers.Conv2DTranspose(1,4,2,'same',activation='tanh')
    ])
    return model
