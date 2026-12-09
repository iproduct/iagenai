import os

import numpy as np
# os.environ['KERAS_BACKEND'] = 'tensorflow' # OR 'torch'

from keras import layers, backend
from keras import models
from keras.datasets import mnist
from keras.utils import to_categorical
import tensorflow as tf
import os
import contextlib
import datetime

from matplotlib import pyplot as plt

# @contextlib.contextmanager
# def options(options):
#   old_opts = tf.config.optimizer.get_experimental_options()
#   tf.config.optimizer.set_experimental_options(options)
#   try:
#     yield
#   finally:
#     tf.config.optimizer.set_experimental_options(old_opts)


if __name__ == '__main__':
    if backend.backend() == "torch":
        # When using the torch backend,
        # torch needs to be imported first, otherwise it will segfault
        # upon import.
        import torch
    print(backend.backend())
    model = models.Sequential()
    model.add(layers.Input((28, 28, 1)))
    model.add(layers.Conv2D(32, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(10, activation='softmax'))
    model.summary()

    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()
    train_images = train_images.reshape((60000, 28, 28, 1))
    train_images = train_images.astype('float32') / 255
    test_images = test_images.reshape((10000, 28, 28, 1))
    test_images = test_images.astype('float32') / 255
    train_labels = to_categorical(train_labels)
    test_labels = to_categorical(test_labels)
    model.compile(
        # optimizer=tf.keras.optimizers.Adam(0.001),
        optimizer='rmsprop',
        loss='categorical_crossentropy',
        metrics=['accuracy'])
    # with options({'constant_folding': True, 'debug_stripper': True}):
    # print(tf.config.optimizer.get_experimental_options())

    logdir = os.path.join("logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    if backend.backend() == "tensorflow":
        tboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir,
                                                     histogram_freq=1,
                                                     profile_batch='1,5')
        model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_split=0.2, validation_freq=1, callbacks=[tboard_callback])
    else:
        model.fit(train_images, train_labels, epochs=5, batch_size=64, validation_split=0.2, validation_freq=1)
    test_loss, test_acc = model.evaluate(test_images, test_labels)
    print(f'Test Accuracy: {test_acc}')
    print(f'Test Loss: {test_loss}')

    # 1. Save weights after training
    model.save_weights("emnist_cnn.weights.h5")

    # 2. Load weights later (requires recreating the exact same architecture first)
    model.load_weights("emnist_cnn.weights.h5")

    grid_x = 8
    grid_y = 3
    plt.figure(figsize=(1 * grid_x, 2 * grid_y))
    for y in range(grid_y):
        for x in range(grid_x):
            index = x + (grid_x * y)
            plt_index = x + (grid_x * y)
            plt.subplot(2 * grid_y, grid_x, 1 + plt_index)
            img_index = index + 500
            pred_data = np.reshape(test_images[img_index], (1, 28, 28, 1))
            pred = model.predict(pred_data, verbose=0)
            plt.imshow(np.reshape(test_images[img_index], (28, 28)), cmap='gray')
            plt.xticks([], [])
            plt.yticks([], [])
            plt.title(str(np.argmax(pred)))
    plt.tight_layout()
    plt.show()

    print('Demo finished')
