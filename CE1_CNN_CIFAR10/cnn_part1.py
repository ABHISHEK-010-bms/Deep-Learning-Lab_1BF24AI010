# CE1 - Hugging Face datasets, NumPy convolution & max-pooling, basic CNN on CIFAR-10
# Run locally:  python cnn_part1.py
# Run on Colab: GPU runtime, paste into a cell, run top to bottom

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================================
# PART 1: Load CIFAR-10 from the Hugging Face Hub
# Dataset card: https://huggingface.co/datasets/uoft-cs/cifar10
# =====================================================================
print("\n===== PART 1: Hugging Face dataset =====")
cifar_dataset = load_dataset("uoft-cs/cifar10")
print(cifar_dataset)

class_names = cifar_dataset["train"].features["label"].names
print("Classes:", class_names)

first_sample = cifar_dataset["train"][0]
first_label = first_sample["label"]
print("First sample label:", first_label, "->", class_names[first_label])

plt.imshow(first_sample["img"])
plt.title(class_names[first_label])
plt.axis("off")
plt.show()


# =====================================================================
# PART 2: Convolution and max-pooling in NumPy, verified on small matrices
# =====================================================================
print("\n===== PART 2: NumPy convolution and max-pooling =====")

def convolve2d(input_matrix, kernel, stride=1, padding=0):
    if padding > 0:
        input_matrix = np.pad(input_matrix, padding, mode="constant", constant_values=0)

    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    output_height = (input_height - kernel_height) // stride + 1
    output_width = (input_width - kernel_width) // stride + 1
    output_matrix = np.zeros((output_height, output_width))

    for row in range(output_height):
        for col in range(output_width):
            row_start = row * stride
            col_start = col * stride
            window = input_matrix[row_start:row_start + kernel_height,
                                  col_start:col_start + kernel_width]
            output_matrix[row, col] = np.sum(window * kernel)

    return output_matrix


def max_pool2d(input_matrix, pool_size=2, stride=2):
    input_height, input_width = input_matrix.shape

    output_height = (input_height - pool_size) // stride + 1
    output_width = (input_width - pool_size) // stride + 1
    output_matrix = np.zeros((output_height, output_width))

    for row in range(output_height):
        for col in range(output_width):
            row_start = row * stride
            col_start = col * stride
            window = input_matrix[row_start:row_start + pool_size,
                                  col_start:col_start + pool_size]
            output_matrix[row, col] = np.max(window)

    return output_matrix


# convolution check
small_input = np.array([[1, 2, 3, 0, 1],
                        [0, 1, 2, 3, 1],
                        [1, 0, 1, 2, 2],
                        [2, 1, 0, 1, 3],
                        [3, 2, 1, 0, 1]])

edge_kernel = np.array([[1, 0, -1],
                        [1, 0, -1],
                        [1, 0, -1]])

conv_output = convolve2d(small_input, edge_kernel)
print("Our convolution output:\n", conv_output)

input_tensor = torch.tensor(small_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
kernel_tensor = torch.tensor(edge_kernel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
torch_output = F.conv2d(input_tensor, kernel_tensor).squeeze().numpy()
print("PyTorch convolution output:\n", torch_output)
print("Convolution match:", np.allclose(conv_output, torch_output))
# hand check: top-left = (1+0+1) - (3+2+1) = -4

# max-pooling check
pool_input = np.array([[1, 3, 2, 4],
                       [5, 6, 1, 2],
                       [7, 2, 9, 0],
                       [1, 8, 3, 4]])

pool_output = max_pool2d(pool_input)
print("Our max-pool output:\n", pool_output)

pool_tensor = torch.tensor(pool_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
torch_pool_output = F.max_pool2d(pool_tensor, kernel_size=2, stride=2).squeeze().numpy()
print("PyTorch max-pool output:\n", torch_pool_output)
print("Max-pool match:", np.allclose(pool_output, torch_pool_output))
# hand check: [[6, 4], [8, 9]]


# =====================================================================
# PART 3: Effect of kernel size, stride and padding on output size
# Output = (Input + 2*Padding - Kernel) // Stride + 1
# =====================================================================
print("\n===== PART 3: Kernel size, stride, padding =====")
test_input = np.arange(49).reshape(7, 7)
input_size = test_input.shape[0]

settings_to_try = [
    # (kernel_size, stride, padding)
    (3, 1, 0),
    (5, 1, 0),
    (3, 2, 0),
    (3, 1, 1),
    (3, 2, 1),
    (5, 1, 2),
]

for kernel_size, stride, padding in settings_to_try:
    test_kernel = np.ones((kernel_size, kernel_size))
    predicted_size = (input_size + 2 * padding - kernel_size) // stride + 1
    actual_output = convolve2d(test_input, test_kernel, stride=stride, padding=padding)
    print(f"Kernel={kernel_size}, Stride={stride}, Padding={padding} -> "
          f"predicted {predicted_size}x{predicted_size}, "
          f"actual {actual_output.shape[0]}x{actual_output.shape[1]}")


# =====================================================================
# PART 4: Subsets (10k train / 2k val / 2k test) and conversion to tensors
# =====================================================================
print("\n===== PART 4: Subsets and tensors =====")
shuffled_train = cifar_dataset["train"].shuffle(seed=42)
shuffled_test = cifar_dataset["test"].shuffle(seed=42)

train_subset = shuffled_train.select(range(0, 10000))
val_subset = shuffled_train.select(range(10000, 12000))   # no overlap with train
test_subset = shuffled_test.select(range(0, 2000))

print("Train size:", len(train_subset))
print("Validation size:", len(val_subset))
print("Test size:", len(test_subset))


def convert_to_tensors(dataset_subset):
    image_list = [np.array(image, dtype=np.float32) for image in dataset_subset["img"]]
    images_array = np.stack(image_list) / 255.0                       # (N, 32, 32, 3), 0-1
    images_tensor = torch.tensor(images_array).permute(0, 3, 1, 2)    # (N, 3, 32, 32)
    labels_tensor = torch.tensor(dataset_subset["label"], dtype=torch.long)
    return images_tensor, labels_tensor


train_images, train_labels = convert_to_tensors(train_subset)
val_images, val_labels = convert_to_tensors(val_subset)
test_images, test_labels = convert_to_tensors(test_subset)

# normalize with mean/std from the TRAIN set only
channel_mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
channel_std = train_images.std(dim=(0, 2, 3), keepdim=True)
print("Channel mean (R, G, B):", channel_mean.flatten())
print("Channel std (R, G, B):", channel_std.flatten())

train_images = (train_images - channel_mean) / channel_std
val_images = (val_images - channel_mean) / channel_std
test_images = (test_images - channel_mean) / channel_std

print("Train images shape:", train_images.shape)
print("Val images shape:", val_images.shape)
print("Test images shape:", test_images.shape)

batch_size = 64
train_loader = DataLoader(TensorDataset(train_images, train_labels), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(val_images, val_labels), batch_size=batch_size)
test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=batch_size)


# =====================================================================
# PART 5: Basic CNN - build, train, evaluate
# =====================================================================
print("\n===== PART 5: Basic CNN =====")

class BasicCNN(nn.Module):
    def __init__(self, number_of_classes=10):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),    # -> 32x32x32
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                            # -> 32x16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # -> 64x16x16
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                            # -> 64x8x8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # -> 128x8x8
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                            # -> 128x4x4
        )
        self.classifier_layers = nn.Sequential(
            nn.Flatten(),                                  # -> 2048
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, number_of_classes),             # -> 10
        )

    def forward(self, images):
        features = self.conv_layers(images)
        class_scores = self.classifier_layers(features)
        return class_scores


cnn_model = BasicCNN().to(device)
print(cnn_model)
total_parameters = sum(parameter.numel() for parameter in cnn_model.parameters())
print("Total parameters:", total_parameters)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(cnn_model.parameters(), lr=0.001)


def run_one_epoch(model, data_loader, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0
    total_correct = 0
    total_images = 0

    with torch.set_grad_enabled(training):
        for batch_images, batch_labels in data_loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            class_scores = model(batch_images)
            loss = loss_function(class_scores, batch_labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_labels.size(0)
            predicted_classes = class_scores.argmax(dim=1)
            total_correct += (predicted_classes == batch_labels).sum().item()
            total_images += batch_labels.size(0)

    return total_loss / total_images, total_correct / total_images


number_of_epochs = 15
training_history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

for epoch in range(1, number_of_epochs + 1):
    train_loss, train_accuracy = run_one_epoch(cnn_model, train_loader, training=True)
    val_loss, val_accuracy = run_one_epoch(cnn_model, val_loader, training=False)

    training_history["train_loss"].append(train_loss)
    training_history["train_accuracy"].append(train_accuracy)
    training_history["val_loss"].append(val_loss)
    training_history["val_accuracy"].append(val_accuracy)

    print(f"Epoch {epoch:2d} | train loss {train_loss:.3f}, train acc {train_accuracy:.3f} "
          f"| val loss {val_loss:.3f}, val acc {val_accuracy:.3f}")

# learning curves
epoch_numbers = range(1, number_of_epochs + 1)
figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))

loss_axis.plot(epoch_numbers, training_history["train_loss"], label="Train")
loss_axis.plot(epoch_numbers, training_history["val_loss"], label="Validation")
loss_axis.set_title("Loss")
loss_axis.set_xlabel("Epoch")
loss_axis.legend()

accuracy_axis.plot(epoch_numbers, training_history["train_accuracy"], label="Train")
accuracy_axis.plot(epoch_numbers, training_history["val_accuracy"], label="Validation")
accuracy_axis.set_title("Accuracy")
accuracy_axis.set_xlabel("Epoch")
accuracy_axis.legend()

plt.tight_layout()
plt.show()

# test set evaluation
cnn_model.eval()
all_predictions = []
all_true_labels = []
with torch.no_grad():
    for batch_images, batch_labels in test_loader:
        class_scores = cnn_model(batch_images.to(device))
        all_predictions.append(class_scores.argmax(dim=1).cpu())
        all_true_labels.append(batch_labels)

all_predictions = torch.cat(all_predictions).numpy()
all_true_labels = torch.cat(all_true_labels).numpy()
test_accuracy = (all_predictions == all_true_labels).mean()
print(f"Test accuracy: {test_accuracy:.3f}")

# confusion matrix: rows = true class, columns = predicted class
confusion_matrix = np.zeros((10, 10), dtype=int)
for true_label, predicted_label in zip(all_true_labels, all_predictions):
    confusion_matrix[true_label, predicted_label] += 1

plt.figure(figsize=(8, 7))
plt.imshow(confusion_matrix, cmap="Blues")
plt.xticks(range(10), class_names, rotation=45)
plt.yticks(range(10), class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (Test Set)")
for row in range(10):
    for col in range(10):
        plt.text(col, row, confusion_matrix[row, col], ha="center", va="center", fontsize=8)
plt.colorbar()
plt.tight_layout()
plt.show()

# example predictions: green = correct, red = wrong
figure, axes = plt.subplots(2, 5, figsize=(12, 5))
for image_index, axis in enumerate(axes.flatten()):
    original_image = test_subset[image_index]["img"]
    predicted_name = class_names[all_predictions[image_index]]
    true_name = class_names[all_true_labels[image_index]]
    title_color = "green" if predicted_name == true_name else "red"

    axis.imshow(original_image)
    axis.set_title(f"Pred: {predicted_name}\nTrue: {true_name}", color=title_color, fontsize=9)
    axis.axis("off")
plt.tight_layout()
plt.show()
