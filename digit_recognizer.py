import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# 1. Load the MNIST dataset (thousands of images of handwritten numbers)
print("Loading data...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Prepare the images (Normalize them so the math is easier for the AI)
x_train, x_test = x_train / 255.0, x_test / 255.0

# 3. Design the "Brain" (The Neural Network)
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)), # Turn the 2D image into a flat line
    layers.Dense(128, activation='relu'),   # A layer of 128 "neurons"
    layers.Dropout(0.2),                   # Helps the AI not "cheat" by memorizing
    layers.Dense(10, activation='softmax') # 10 outputs (one for each digit 0-9)
])

# 4. Tell the model how to learn
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the AI (It looks at the images and learns)
print("Training the AI...")
model.fit(x_train, y_train, epochs=3)

# 6. Test the AI on images it has NEVER seen before
print("\nTesting the AI...")
model.evaluate(x_test, y_test, verbose=2)

# 7. Show one of the images the AI recognized
plt.imshow(x_test[0], cmap='gray')
plt.title("Sample Image from Test Data")
plt.show()