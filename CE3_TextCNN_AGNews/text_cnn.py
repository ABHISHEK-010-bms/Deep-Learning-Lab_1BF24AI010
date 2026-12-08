# CE3 - Multi-kernel 1D CNN for AG News + gated convolution extension + ablation
# Abhishek S - 1BF24AI010 - Deep Learning Lab
# Requires: numpy, matplotlib, torch, datasets, huggingface_hub
# Run locally:  python text_cnn.py


# # CE3 - Multi-kernel 1D CNN for AG News text classification
# **Abhishek S - 1BF24AI010 - Deep Learning Lab**
#
# 1. Load AG News from the Hugging Face Hub
# 2. Tokenize, build a vocabulary, encode headlines as word IDs
# 3. Baseline: mean-pooled word embeddings (bag of words)
# 4. Multi-kernel 1D CNN (kernel sizes 3, 4, 5 in parallel)
# 5. Student extension: **gated convolution** (GLU-style gate on every conv filter)
# 6. Ablation: gate on vs gate removed vs gate removed with the same parameter count, 3 seeds each
# 7. Final test evaluation: accuracies, confusion matrix, example predictions


# (Colab only) %pip install -q datasets huggingface_hub matplotlib


# ## 1. Load AG News


import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

news_dataset = load_dataset("fancyzhx/ag_news")
print(news_dataset)

class_names = news_dataset["train"].features["label"].names
print("Classes:", class_names)

for example_index in range(3):
    example = news_dataset["train"][example_index]
    print(f"\n[{class_names[example['label']]}] {example['text']}")


# ## 2. Text to numbers
# Subsets: 20,000 train / 2,000 validation (from the train split, no overlap) / 2,000 test.
# Vocabulary is built from the **train subset only**. ID 0 = `<pad>`, ID 1 = `<unk>`. Every headline is cut or padded to 60 tokens.


import re
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader

shuffled_train = news_dataset["train"].shuffle(seed=42)
shuffled_test = news_dataset["test"].shuffle(seed=42)
train_subset = shuffled_train.select(range(0, 20000))
val_subset = shuffled_train.select(range(20000, 22000))
test_subset = shuffled_test.select(range(0, 2000))

def tokenize(text):
    text = text.lower().replace("\\", " ")
    return re.findall(r"[a-z0-9']+", text)

print("Example tokens:", tokenize(train_subset[0]["text"])[:15])

word_counts = Counter()
for text in train_subset["text"]:
    word_counts.update(tokenize(text))

PAD_ID, UNK_ID = 0, 1
vocabulary = {"<pad>": PAD_ID, "<unk>": UNK_ID}
for word, count in word_counts.most_common(20000):
    if count >= 2:
        vocabulary[word] = len(vocabulary)
print("Vocabulary size:", len(vocabulary))

max_length = 60

def encode(text):
    word_ids = [vocabulary.get(word, UNK_ID) for word in tokenize(text)][:max_length]
    return word_ids + [PAD_ID] * (max_length - len(word_ids))

def encode_subset(dataset_subset):
    word_id_tensor = torch.tensor([encode(text) for text in dataset_subset["text"]], dtype=torch.long)
    label_tensor = torch.tensor(dataset_subset["label"], dtype=torch.long)
    return word_id_tensor, label_tensor

train_ids, train_labels = encode_subset(train_subset)
val_ids, val_labels = encode_subset(val_subset)
test_ids, test_labels = encode_subset(test_subset)

headline_lengths = [len(tokenize(text)) for text in train_subset["text"]]
print(f"Average length: {np.mean(headline_lengths):.1f} words, "
      f"longer than {max_length}: {np.mean(np.array(headline_lengths) > max_length) * 100:.1f}%")
unknown_rate = (val_ids == UNK_ID).sum().item() / (val_ids != PAD_ID).sum().item()
print(f"Unknown words in val: {unknown_rate * 100:.1f}%")
print("Encoded example:", train_ids[0][:15].tolist())
print("Shapes:", train_ids.shape, val_ids.shape, test_ids.shape)
print("Train class counts:", torch.bincount(train_labels).tolist())

batch_size = 64
train_loader = DataLoader(TensorDataset(train_ids, train_labels), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(val_ids, val_labels), batch_size=batch_size)
test_loader = DataLoader(TensorDataset(test_ids, test_labels), batch_size=batch_size)


# ## 3. Training helpers + mean-pooled embedding baseline
# The baseline averages the embeddings of all real words (padding excluded) and feeds the average to one linear layer.
# It ignores word order completely ("bag of words").


import time

loss_function = nn.CrossEntropyLoss()
number_of_epochs = 8

def run_one_epoch(model, data_loader, optimizer, training):
    model.train() if training else model.eval()
    total_loss, total_correct, total_examples = 0, 0, 0

    with torch.set_grad_enabled(training):
        for batch_ids, batch_labels in data_loader:
            batch_ids, batch_labels = batch_ids.to(device), batch_labels.to(device)
            class_scores = model(batch_ids)
            loss = loss_function(class_scores, batch_labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * batch_labels.size(0)
            total_correct += (class_scores.argmax(dim=1) == batch_labels).sum().item()
            total_examples += batch_labels.size(0)

    return total_loss / total_examples, total_correct / total_examples


def train_model(model, number_of_epochs=number_of_epochs, learning_rate=0.001, verbose=True):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    start_time = time.time()
    for epoch in range(1, number_of_epochs + 1):
        train_loss, train_accuracy = run_one_epoch(model, train_loader, optimizer, True)
        val_loss, val_accuracy = run_one_epoch(model, val_loader, optimizer, False)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        if verbose:
            print(f"Epoch {epoch:2d} | train loss {train_loss:.3f}, acc {train_accuracy:.3f} "
                  f"| val loss {val_loss:.3f}, acc {val_accuracy:.3f}")
    if verbose:
        print(f"Training time: {time.time() - start_time:.0f}s")
    return history


def evaluate(model, data_loader):
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch_ids, _ in data_loader:
            predictions.append(model(batch_ids.to(device)).argmax(dim=1).cpu())
    return torch.cat(predictions).numpy()


def plot_comparison(histories):
    figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))
    for model_name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        line, = loss_axis.plot(epochs, history["train_loss"], label=f"{model_name} train")
        loss_axis.plot(epochs, history["val_loss"], "--", color=line.get_color(), label=f"{model_name} val")
        accuracy_axis.plot(epochs, history["val_accuracy"], color=line.get_color(), label=f"{model_name} val")
    loss_axis.set_title("Loss (solid = train, dashed = val)")
    accuracy_axis.set_title("Validation accuracy")
    for axis in (loss_axis, accuracy_axis):
        axis.set_xlabel("Epoch")
        axis.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


vocabulary_size = len(vocabulary)
embedding_size = 100
number_of_classes = len(class_names)

class MeanPoolBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=PAD_ID)
        self.output_layer = nn.Linear(embedding_size, number_of_classes)

    def forward(self, word_ids):
        word_vectors = self.embedding(word_ids)                        # (batch, 60, 100)
        real_word_mask = (word_ids != PAD_ID).unsqueeze(-1).float()   # 1 = real word, 0 = padding
        summed_vectors = (word_vectors * real_word_mask).sum(dim=1)   # (batch, 100)
        word_counts = real_word_mask.sum(dim=1).clamp(min=1)
        mean_vector = summed_vectors / word_counts                    # average over real words only
        return self.output_layer(mean_vector)


torch.manual_seed(42)
baseline_model = MeanPoolBaseline().to(device)
print("Baseline params:", count_parameters(baseline_model))
baseline_history = train_model(baseline_model)


# ## 4. Multi-kernel 1D CNN
# Each headline is a sequence of 60 word vectors of size 100. A **1D convolution** slides along the sequence:
# a kernel of size 3 looks at 3 consecutive words (a trigram) at a time.
#
# Three convolutions run **in parallel** with kernel sizes 3, 4 and 5 (100 filters each), so the model detects
# 2-to-5-word phrases of different lengths. Each filter's output is **max-pooled over time**: the single strongest
# match anywhere in the headline. The three pooled vectors are concatenated (300 values), then dropout and a linear layer.
#
# Output length of each conv (CE1 formula, stride 1, no padding): 60 - k + 1, so 58, 57, 56.


class MultiKernelCNN(nn.Module):
    def __init__(self, kernel_sizes=(3, 4, 5), filters_per_kernel=100, use_gate=False, dropout=0.5):
        super().__init__()
        self.use_gate = use_gate
        self.embedding = nn.Embedding(vocabulary_size, embedding_size, padding_idx=PAD_ID)
        # with the gate, each conv makes 2x channels: half are content, half are gate values
        conv_channels = filters_per_kernel * 2 if use_gate else filters_per_kernel
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_size, conv_channels, kernel_size=k) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(filters_per_kernel * len(kernel_sizes), number_of_classes)

    def convolve(self, word_ids):
        # Conv1d wants (batch, channels, length), so move the embedding size to the channel position
        word_vectors = self.embedding(word_ids).transpose(1, 2)      # (batch, 100, 60)
        feature_maps = []
        for convolution in self.convolutions:
            conv_output = convolution(word_vectors)                  # (batch, channels, 60-k+1)
            if self.use_gate:
                content, gate = conv_output.chunk(2, dim=1)
                conv_output = content * torch.sigmoid(gate)          # gate in (0,1) decides how much passes
            else:
                conv_output = F.relu(conv_output)
            feature_maps.append(conv_output)
        return feature_maps

    def forward(self, word_ids):
        pooled = [feature_map.max(dim=2).values for feature_map in self.convolve(word_ids)]  # max over time
        combined = torch.cat(pooled, dim=1)                          # (batch, 300)
        return self.output_layer(self.dropout(combined))


torch.manual_seed(42)
cnn_model = MultiKernelCNN(use_gate=False).to(device)
print("CNN params:", count_parameters(cnn_model))
with torch.no_grad():
    shape_check = cnn_model.convolve(train_ids[:2].to(device))
for kernel_size, feature_map in zip((3, 4, 5), shape_check):
    print(f"kernel {kernel_size}: conv output shape {tuple(feature_map.shape)}")

cnn_history = train_model(cnn_model)


# ## 5. Extension: gated convolution
# Each conv filter gets a twin "gate" filter. For every position in the headline:
#
# `output = content * sigmoid(gate)`
#
# The sigmoid gate is between 0 and 1, so the model **learns when a detected phrase should be passed on or switched off**,
# depending on the context in the window. This replaces ReLU (which just cuts negatives) with a learned, smooth on/off switch,
# and the gradient can flow through the linear `content` path without being squashed. This is the GLU idea from
# gated convolutional language models (Dauphin et al., 2017).


torch.manual_seed(42)
gated_cnn_model = MultiKernelCNN(use_gate=True).to(device)
print("Gated CNN params:", count_parameters(gated_cnn_model))
gated_history = train_model(gated_cnn_model)

plot_comparison({
    "Mean-pool baseline": baseline_history,
    "Multi-kernel CNN": cnn_history,
    "Gated CNN": gated_history,
})


# ## 6. Ablation: does the gate actually help?
# Ablation = remove one component, keep everything else identical, and measure the change.
# The gated CNN has about 2x the conv parameters, so a second ablation also checks whether any gain is just from **more parameters**:
#
# | Variant | What changes |
# |---|---|
# | Gated CNN (full) | GLU gate, 100 filters per kernel |
# | No gate | gate removed, ReLU instead, 100 filters per kernel |
# | No gate, param-matched | gate removed, ReLU, 200 filters per kernel (about the same parameter count as gated) |
#
# Each variant is trained with **3 different random seeds** so one lucky run can't decide the result. We report mean and standard deviation.


ablation_variants = {
    "Gated CNN (full)": dict(use_gate=True, filters_per_kernel=100),
    "No gate": dict(use_gate=False, filters_per_kernel=100),
    "No gate, param-matched": dict(use_gate=False, filters_per_kernel=200),
}
ablation_seeds = [1, 2, 3]
ablation_results = {}

for variant_name, variant_settings in ablation_variants.items():
    best_val_accuracies, test_accuracies = [], []
    for seed in ablation_seeds:
        torch.manual_seed(seed)
        model = MultiKernelCNN(**variant_settings).to(device)
        history = train_model(model, number_of_epochs=5, verbose=False)   # 5 epochs: val peaks early
        test_accuracy = (evaluate(model, test_loader) == test_labels.numpy()).mean()
        best_val_accuracies.append(max(history["val_accuracy"]))
        test_accuracies.append(test_accuracy)
        print(f"{variant_name:24s} seed {seed} | params {count_parameters(model):,} | "
              f"best val {max(history['val_accuracy']):.4f} | test {test_accuracy:.4f}")
    ablation_results[variant_name] = (count_parameters(model), best_val_accuracies, test_accuracies)

print("\n" + "=" * 78)
print(f"{'Variant':24s} {'Params':>10s} {'Best val acc':>18s} {'Test acc':>18s}")
for variant_name, (parameters, val_list, test_list) in ablation_results.items():
    print(f"{variant_name:24s} {parameters:>10,} "
          f"{np.mean(val_list):.4f} +/- {np.std(val_list):.4f}  {np.mean(test_list):.4f} +/- {np.std(test_list):.4f}")


variant_names = list(ablation_results.keys())
test_means = [np.mean(ablation_results[name][2]) * 100 for name in variant_names]
test_stds = [np.std(ablation_results[name][2]) * 100 for name in variant_names]

plt.figure(figsize=(7, 4))
plt.bar(variant_names, test_means, yerr=test_stds, capsize=6, color=["#4C72B0", "#DD8452", "#55A868"])
for position, (mean_value, std_value) in enumerate(zip(test_means, test_stds)):
    plt.text(position, mean_value + std_value + 0.05, f"{mean_value:.2f}", ha="center")
plt.ylim(min(test_means) - 2, max(test_means) + 1.5)
plt.ylabel("Test accuracy (%)")
plt.title("Ablation: test accuracy, mean +/- std over 3 seeds")
plt.tight_layout()
plt.show()


# ## 7. Final test evaluation


final_models = {
    "Mean-pool baseline": baseline_model,
    "Multi-kernel CNN": cnn_model,
    "Gated CNN": gated_cnn_model,
}
true_labels = test_labels.numpy()
final_predictions = {}
for model_name, model in final_models.items():
    final_predictions[model_name] = evaluate(model, test_loader)
    print(f"{model_name:20s} test accuracy: {(final_predictions[model_name] == true_labels).mean():.4f}")

gated_predictions = final_predictions["Gated CNN"]
confusion_matrix = np.zeros((number_of_classes, number_of_classes), dtype=int)
for true_label, predicted_label in zip(true_labels, gated_predictions):
    confusion_matrix[true_label, predicted_label] += 1

plt.figure(figsize=(5.5, 4.5))
plt.imshow(confusion_matrix, cmap="Blues")
plt.xticks(range(number_of_classes), class_names)
plt.yticks(range(number_of_classes), class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Gated CNN - confusion matrix (test)")
for row in range(number_of_classes):
    for col in range(number_of_classes):
        plt.text(col, row, confusion_matrix[row, col], ha="center", va="center",
                 color="white" if confusion_matrix[row, col] > confusion_matrix.max() / 2 else "black")
plt.colorbar()
plt.tight_layout()
plt.show()

print("Per-class accuracy (gated CNN):")
for class_index, class_name in enumerate(class_names):
    print(f"  {class_name:10s} {confusion_matrix[class_index, class_index] / confusion_matrix[class_index].sum():.3f}")


# example predictions: first 4 correct and first 4 wrong test headlines (gated CNN)
correct_indices = np.where(gated_predictions == true_labels)[0][:4]
wrong_indices = np.where(gated_predictions != true_labels)[0][:4]

for title, indices in (("CORRECT", correct_indices), ("WRONG", wrong_indices)):
    print(f"===== {title} =====")
    for index in indices:
        headline = test_subset[int(index)]["text"].replace("\\", " ")
        print(f"True: {class_names[true_labels[index]]:9s} | Pred: {class_names[gated_predictions[index]]:9s} | "
              f"{headline[:110]}...")
    print()


# ## 8. Results and discussion
#
# | Model | Test accuracy |
# |---|---|
# | Mean-pool baseline | 88.4% |
# | Multi-kernel CNN | 86.5% |
# | Gated CNN (extension) | 86.6% |
#
# **Ablation result: the gate did not help here.** Gated 86.2%, no gate 86.2%, no gate with matched parameters 85.8%
# (mean over 3 seeds). All differences are far smaller than the seed-to-seed spread (about +/- 0.6%), so the gate's
# contribution on this setup is effectively zero. The param-matched run also shows that simply adding filters does not help.
#
# **Why the simple baseline wins:** AG News topics are mostly given away by single keywords ("stocks" = Business,
# "scored" = Sports), which a bag of words captures fully. With only 20k training headlines, the CNNs (about 120k extra conv
# weights on top of the same embedding table) overfit sooner: their val loss bottoms out around epoch 4 and rises after,
# while the baseline's val loss keeps falling. Phrase features (what the CNN and the gate add) would matter more with more
# data, pretrained embeddings, or a task where word order changes the meaning.
#
# **Errors:** Sports is easiest (95.7%). Business and Sci/Tech get confused with each other most, since tech-company news
# (Amazon, gaming industry) uses both vocabularies.
