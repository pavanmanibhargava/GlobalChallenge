from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

def build_model():
    base = EfficientNetB0(include_top=False, weights='imagenet', input_shape=(64,64,3))

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(128, activation='relu')(x)
    output = layers.Dense(4, activation='softmax')(x)

    model = models.Model(base.input, output)
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model
