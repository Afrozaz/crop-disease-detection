import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_model

train_dir = 'dataset/train'
val_dir = 'dataset/val'

datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(train_dir, target_size=(128,128), batch_size=32)
val_data = datagen.flow_from_directory(val_dir, target_size=(128,128), batch_size=32)

model = build_model(num_classes=train_data.num_classes)
model.fit(train_data, validation_data=val_data, epochs=10)
model.save("crop_model.h5")
