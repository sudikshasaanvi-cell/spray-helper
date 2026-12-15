"""Stronger fine-tune on field photos with augmentation."""
import os, json, random
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import config
import predict

SEED = config.SEED
IMG_SIZE = config.IMG_SIZE
BATCH = config.BATCH
model, class_names = predict.load()
name_to_idx = {n: i for i, n in enumerate(class_names)}

# lab
LAB_ROOT = "data/tomato/train"
lab_paths, lab_labels = [], []
for cname in os.listdir(LAB_ROOT):
    folder = os.path.join(LAB_ROOT, cname)
    if not os.path.isdir(folder) or cname not in name_to_idx: continue
    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png"))]
    files = files[:config.MAX_PER_CLASS]
    for f in files:
        lab_paths.append(os.path.join(folder, f)); lab_labels.append(name_to_idx[cname])

# field 70/30
FIELD_DIR = "field_test"
ft, fl = [], []
test = []
rng = random.Random(SEED)
for cname in os.listdir(FIELD_DIR):
    folder = os.path.join(FIELD_DIR, cname)
    if not os.path.isdir(folder) or cname not in name_to_idx: continue
    files = sorted([f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png"))])
    rng.shuffle(files)
    cut = int(0.7*len(files))
    for f in files[:cut]:
        ft.append(os.path.join(folder, f)); fl.append(name_to_idx[cname])
    for f in files[cut:]:
        test.append((os.path.join(folder, f), name_to_idx[cname]))

all_paths = np.array(lab_paths + ft)
all_labels = np.array(lab_labels + fl)

aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.2),
])

def load_img(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype("float32")

def make_ds(paths_arr, ys, shuffle=False, augment=False):
    def gen():
        for p, y in zip(paths_arr, ys):
            yield load_img(p), y
    ds = tf.data.Dataset.from_generator(gen, output_signature=(
        tf.TensorSpec(shape=(IMG_SIZE,IMG_SIZE,3),dtype=tf.float32),
        tf.TensorSpec(shape=(),dtype=tf.int32)))
    if shuffle: ds = ds.shuffle(2000, seed=SEED)
    ds = ds.batch(BATCH)
    if augment:
        ds = ds.map(lambda x,y: (aug(x,training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_ds(all_paths, all_labels, shuffle=True, augment=True)

base = model.get_layer("mobilenetv2_1.00_160")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-6),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

for ep in range(10):
    h = model.fit(train_ds, epochs=1, verbose=1)
    print(f"ft2 epoch {ep+1}: acc={h.history['accuracy'][-1]:.4f}")

model.save("model/tomato.keras")
predict._cached_model = None
predict._cached_names = None

# eval on held-out
correct=0
for path,true_idx in test:
    img=cv2.imread(path)
    label,conf=predict.predict(img)
    pred=name_to_idx.get(label,-1) if label!="retake" else -1
    if pred==true_idx: correct+=1
acc=correct/len(test) if test else 0
print(f"Held-out acc after ft2: {acc:.4f} ({correct}/{len(test)})")
with open("results/field_accuracy_after.txt","a") as f:
    f.write(f"\nAfter ft2 (10 epochs, aug): {acc:.4f} ({correct}/{len(test)})\n")
