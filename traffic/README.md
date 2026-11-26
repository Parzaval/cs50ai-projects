Traffic

Starting model
I started with a convolutional neural network that had 8 layers.
After 10 epochs it reached 0,8389 training accuracywith 0,5032 loss and 95.61% test accuracy.

Experiments
Experiment 1: Removed Dropout(0.5)
Test accuracy stayed about the same. I think this happened because without dropout the model memorizes the training images more easily.

**Experiment 2: Remoced second Conv2D + MaxPooling
Test accuracy became slightly worse. I think with one fewer pooling step,the image stays bigger going into flatten.
