# CE2 - Residual vs plain CNNs, batch norm, data augmentation, transfer learning
#       (frozen vs partial fine-tuning), feature maps and Grad-CAM on CIFAR-10
# Requires: numpy, matplotlib, torch, torchvision, datasets, huggingface_hub, pillow
# Run locally:  python cnn_part2.py
# Run on Colab: GPU runtime, paste into a cell, run top to bottom

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset
from torchvision.models import resnet18, ResNet18_Weights

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================================
# PART 1: Data - CIFAR-10 subsets (10k train / 2k val / 2k test)
# =====================================================================
print("\n===== PART 1: Data =====")
cifar_dataset = load_dataset("uoft-cs/cifar10")
class_names = cifar_dataset["train"].features["label"].names

shuffled_train = cifar_dataset["train"].shuffle(seed=42)
shuffled_test = cifar_dataset["test"].shuffle(seed=42)
train_subset = shuffled_train.select(range(0, 10000))
val_subset = shuffled_train.select(range(10000, 12000))
test_subset = shuffled_test.select(range(0, 2000))


def convert_to_tensors(dataset_subset):
    image_list = [np.array(image, dtype=np.float32) for image in dataset_subset["img"]]
    images_array = np.stack(image_list) / 255.0
    images_tensor = torch.tensor(images_array).permute(0, 3, 1, 2)
    labels_tensor = torch.tensor(dataset_subset["label"], dtype=torch.long)
    return images_tensor, labels_tensor


train_images, train_labels = convert_to_tensors(train_subset)
val_images, val_labels = convert_to_tensors(val_subset)
test_images, test_labels = convert_to_tensors(test_subset)

channel_mean = train_images.mean(dim=(0, 2, 3), keepdim=True)
channel_std = train_images.std(dim=(0, 2, 3), keepdim=True)
train_images = (train_images - channel_mean) / channel_std
val_images = (val_images - channel_mean) / channel_std
test_images = (test_images - channel_mean) / channel_std

batch_size = 64
train_loader = DataLoader(TensorDataset(train_images, train_labels), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(val_images, val_labels), batch_size=batch_size)
test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=batch_size)

print("Train:", train_images.shape, "| Val:", val_images.shape, "| Test:", test_images.shape)


# =====================================================================
# Shared training helpers
# =====================================================================
loss_function = nn.CrossEntropyLoss()


def run_one_epoch(model, data_loader, optimizer, training, augment_function=None):
    model.train() if training else model.eval()
    total_loss, total_correct, total_images = 0, 0, 0

    with torch.set_grad_enabled(training):
        for batch_images, batch_labels in data_loader:
            batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
            if training and augment_function is not None:
                batch_images = augment_function(batch_images)

            class_scores = model(batch_images)
            loss = loss_function(class_scores, batch_labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_labels.size(0)
            total_correct += (class_scores.argmax(dim=1) == batch_labels).sum().item()
            total_images += batch_labels.size(0)

    return total_loss / total_images, total_correct / total_images


def train_model(model, number_of_epochs=15, learning_rate=0.001, augment_function=None,
                train_data=None, val_data=None):
    train_data = train_data or train_loader
    val_data = val_data or val_loader
    # only weights that are allowed to train go to the optimizer (matters for frozen models)
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)

    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    for epoch in range(1, number_of_epochs + 1):
        train_loss, train_accuracy = run_one_epoch(model, train_data, optimizer, True, augment_function)
        val_loss, val_accuracy = run_one_epoch(model, val_data, optimizer, False)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        print(f"Epoch {epoch:2d} | train loss {train_loss:.3f}, acc {train_accuracy:.3f} "
              f"| val loss {val_loss:.3f}, acc {val_accuracy:.3f}")
    return history


def plot_comparison(histories):
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))
    for model_name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        loss_axis.plot(epochs, history["train_loss"], label=f"{model_name} train")
        loss_axis.plot(epochs, history["val_loss"], "--", label=f"{model_name} val")
        accuracy_axis.plot(epochs, history["val_accuracy"], label=f"{model_name} val")
    loss_axis.set_title("Loss (solid = train, dashed = val)")
    accuracy_axis.set_title("Validation accuracy")
    for axis in (loss_axis, accuracy_axis):
        axis.set_xlabel("Epoch")
        axis.legend()
    plt.tight_layout()
    plt.show()


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =====================================================================
# PART 2: Plain vs residual CNN (identical except for the skip connection)
# =====================================================================
print("\n===== PART 2: Plain vs residual CNN =====")

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_residual=False, use_batchnorm=False):
        super().__init__()
        self.use_residual = use_residual

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm1 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        self.norm2 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()

        # 1x1 conv to reshape x when stride or channel count changes
        # (built in both models so parameter counts match; only used when use_residual=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity(),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.use_residual:
            out = out + self.shortcut(x)     # skip connection: F(x) + x
        return F.relu(out)


class DeepCNN(nn.Module):
    def __init__(self, use_residual=False, use_batchnorm=False, number_of_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32) if use_batchnorm else nn.Identity(),
            nn.ReLU(),
        )
        settings = dict(use_residual=use_residual, use_batchnorm=use_batchnorm)
        self.blocks = nn.Sequential(
            ConvBlock(32, 32, stride=1, **settings),     # 32x32
            ConvBlock(32, 32, stride=1, **settings),
            ConvBlock(32, 64, stride=2, **settings),     # -> 16x16
            ConvBlock(64, 64, stride=1, **settings),
            ConvBlock(64, 128, stride=2, **settings),    # -> 8x8
            ConvBlock(128, 128, stride=1, **settings),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, number_of_classes),
        )

    def forward(self, images):
        return self.classifier(self.blocks(self.stem(images)))


plain_model = DeepCNN(use_residual=False).to(device)
residual_model = DeepCNN(use_residual=True).to(device)
print("Plain params:", count_trainable(plain_model))
print("Residual params:", count_trainable(residual_model))

print("=== Training PLAIN CNN ===")
plain_history = train_model(plain_model)
print("\n=== Training RESIDUAL CNN ===")
residual_history = train_model(residual_model)

plot_comparison({"Plain": plain_history, "Residual": residual_history})


# =====================================================================
# PART 3: Batch normalization and data augmentation
# =====================================================================
print("\n===== PART 3: Batch norm + augmentation =====")

def augment_batch(images):
    batch_size = images.size(0)

    # random horizontal flip (50% chance per image)
    flip_mask = torch.rand(batch_size, device=images.device) < 0.5
    images = torch.where(flip_mask.view(-1, 1, 1, 1), images.flip(dims=[3]), images)

    # random crop: pad 4 pixels, cut a random 32x32 window
    padded_images = F.pad(images, (4, 4, 4, 4), mode="reflect")
    crop_offsets = torch.randint(0, 9, (batch_size, 2)).tolist()
    cropped_images = [padded_images[index, :, top:top + 32, left:left + 32]
                      for index, (top, left) in enumerate(crop_offsets)]
    return torch.stack(cropped_images)


# show one image augmented 6 ways
example_image = train_images[0:1].repeat(6, 1, 1, 1)
augmented_examples = augment_batch(example_image) * channel_std + channel_mean
figure, axes = plt.subplots(1, 6, figsize=(12, 2.5))
for axis, image in zip(axes, augmented_examples):
    axis.imshow(image.permute(1, 2, 0).clamp(0, 1).numpy())
    axis.axis("off")
plt.suptitle(f"Augmented versions of one '{class_names[train_labels[0]]}' image")
plt.show()

print("=== RESIDUAL + BATCHNORM ===")
residual_bn_model = DeepCNN(use_residual=True, use_batchnorm=True).to(device)
residual_bn_history = train_model(residual_bn_model)

print("\n=== RESIDUAL + BATCHNORM + AUGMENTATION ===")
residual_bn_aug_model = DeepCNN(use_residual=True, use_batchnorm=True).to(device)
residual_bn_aug_history = train_model(residual_bn_aug_model, augment_function=augment_batch)

plot_comparison({
    "Residual": residual_history,
    "Res+BN": residual_bn_history,
    "Res+BN+Aug": residual_bn_aug_history,
})


# =====================================================================
# PART 4: Pretrained ResNet-18 - frozen feature extraction vs partial fine-tuning
# =====================================================================
print("\n===== PART 4: Transfer learning =====")

imagenet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
imagenet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
cifar_mean_on_device = channel_mean.to(device)
cifar_std_on_device = channel_std.to(device)


class PretrainedResNet(nn.Module):
    def __init__(self, unfreeze_last_block=False, input_size=96, number_of_classes=10):
        super().__init__()
        self.input_size = input_size
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if unfreeze_last_block:
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True

        # new 10-class output layer (trainable)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, number_of_classes)

    def forward(self, images):
        images = images * cifar_std_on_device + cifar_mean_on_device        # undo CIFAR normalization
        images = F.interpolate(images, size=self.input_size, mode="bilinear", align_corners=False)
        images = (images - imagenet_mean) / imagenet_std                    # ImageNet normalization
        return self.backbone(images)

    def train(self, mode=True):
        super().train(mode)
        # frozen batchnorm layers stay in eval mode so their running stats don't change
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(p.requires_grad for p in module.parameters()):
                module.eval()
        return self


print("=== FROZEN FEATURE EXTRACTION ===")
frozen_model = PretrainedResNet(unfreeze_last_block=False).to(device)
print("Trainable params:", count_trainable(frozen_model))
frozen_history = train_model(frozen_model, number_of_epochs=10, learning_rate=0.001,
                             augment_function=augment_batch)

print("\n=== PARTIAL FINE-TUNING (layer4 + fc) ===")
finetune_model = PretrainedResNet(unfreeze_last_block=True).to(device)
print("Trainable params:", count_trainable(finetune_model))
finetune_history = train_model(finetune_model, number_of_epochs=10, learning_rate=0.0003,
                               augment_function=augment_batch)

plot_comparison({
    "Res+BN+Aug (scratch)": residual_bn_aug_history,
    "Frozen": frozen_history,
    "Fine-tuned": finetune_history,
})


# =====================================================================
# PART 5: Feature maps (forward hooks)
# =====================================================================
print("\n===== PART 5: Feature maps =====")
feature_maps = {}


def save_output(layer_name):
    def hook(module, inputs, output):
        feature_maps[layer_name] = output.detach().cpu()
    return hook


layers_to_watch = {
    "Stem (32x32)": residual_bn_aug_model.stem,
    "Block 2 (32x32)": residual_bn_aug_model.blocks[1],
    "Block 4 (16x16)": residual_bn_aug_model.blocks[3],
    "Block 6 (8x8)": residual_bn_aug_model.blocks[5],
}
hook_handles = [layer.register_forward_hook(save_output(name)) for name, layer in layers_to_watch.items()]

image_index = 0
residual_bn_aug_model.eval()
with torch.no_grad():
    residual_bn_aug_model(test_images[image_index:image_index + 1].to(device))
for handle in hook_handles:
    handle.remove()

plt.figure(figsize=(2.5, 2.5))
plt.imshow(test_subset[image_index]["img"])
plt.title(f"Input: {class_names[test_labels[image_index]]}")
plt.axis("off")
plt.show()

channels_to_show = 8
figure, axes = plt.subplots(len(layers_to_watch), channels_to_show, figsize=(14, 7))
for row, (layer_name, layer_output) in enumerate(feature_maps.items()):
    for channel in range(channels_to_show):
        axes[row, channel].imshow(layer_output[0, channel], cmap="viridis")
        axes[row, channel].axis("off")
    axes[row, 0].set_title(f"{layer_name} - {layer_output.shape[1]} channels", loc="left", fontsize=10)
plt.tight_layout()
plt.show()


# =====================================================================
# PART 6: Grad-CAM
# =====================================================================
print("\n===== PART 6: Grad-CAM =====")

def compute_gradcam(model, target_layer, input_image, target_class=None):
    saved = {}

    def forward_hook(module, inputs, output):
        saved["activations"] = output
        output.register_hook(lambda gradient: saved.__setitem__("gradients", gradient))

    hook_handle = target_layer.register_forward_hook(forward_hook)
    model.eval()
    class_scores = model(input_image)
    hook_handle.remove()

    if target_class is None:
        target_class = class_scores.argmax(dim=1).item()

    model.zero_grad()
    class_scores[0, target_class].backward()

    activations = saved["activations"].detach()[0]     # (channels, H, W)
    gradients = saved["gradients"].detach()[0]

    channel_weights = gradients.mean(dim=(1, 2))
    heatmap = F.relu((channel_weights[:, None, None] * activations).sum(dim=0))
    heatmap = heatmap / (heatmap.max() + 1e-8)
    heatmap = F.interpolate(heatmap[None, None], size=(32, 32),
                            mode="bilinear", align_corners=False)[0, 0]
    return heatmap.cpu().numpy(), target_class


models_to_explain = {
    "Scratch (Res+BN+Aug)": (residual_bn_aug_model, residual_bn_aug_model.blocks[5]),
    "Fine-tuned ResNet-18": (finetune_model, finetune_model.backbone.layer4),
}
image_indices = [0, 1, 2, 3, 4, 5]

figure, axes = plt.subplots(len(models_to_explain) + 1, len(image_indices), figsize=(14, 7))
for column, image_index in enumerate(image_indices):
    original_image = test_subset[image_index]["img"]
    true_name = class_names[test_labels[image_index]]

    axes[0, column].imshow(original_image)
    axes[0, column].set_title(f"True: {true_name}", fontsize=9)
    axes[0, column].axis("off")

    input_image = test_images[image_index:image_index + 1].to(device)
    for row, (model_name, (model, target_layer)) in enumerate(models_to_explain.items(), start=1):
        heatmap, predicted_class = compute_gradcam(model, target_layer, input_image)
        predicted_name = class_names[predicted_class]
        title_color = "green" if predicted_name == true_name else "red"

        axes[row, column].imshow(original_image)
        axes[row, column].imshow(heatmap, cmap="jet", alpha=0.5)
        axes[row, column].set_title(f"{model_name}\nPred: {predicted_name}", fontsize=8, color=title_color)
        axes[row, column].axis("off")

plt.tight_layout()
plt.show()
