# CE3 Part B - Basic RNN + backpropagation through time in NumPy, spoken digit classification
# Abhishek S - 1BF24AI010 - Deep Learning Lab
# Requires: numpy, matplotlib, librosa, git (to download the Free Spoken Digit Dataset)
# Run locally:  python rnn_numpy.py


# # CE3 Part B - Basic RNN and backpropagation through time in NumPy
# **Abhishek S - 1BF24AI010 - Deep Learning Lab**
#
# 1. A vanilla (Elman) RNN written from scratch in NumPy: forward pass and full BPTT
# 2. Numerical gradient check (and why truncated BPTT fails it)
# 3. Spoken digit recognition: prepare MFCC sequences from the Free Spoken Digit Dataset
# 4. Train the NumPy RNN with mini-batch Adam and gradient clipping
# 5. Evaluate: learning curves, test accuracy, confusion matrix
# 6. Visualize how the hidden state evolves over time, and how gradients shrink going back in time


# (Colab only) %pip install -q librosa matplotlib


# ## 1. The RNN
# At every time step t, with input frame x_t:
#
# - h_t = tanh(W_xh x_t + W_hh h_(t-1) + b_h), starting from h_0 = 0
# - After the last step T: scores = W_hy h_T + b_y, then softmax and cross-entropy loss
#
# **BPTT** runs the chain rule backwards through every time step. The gradient arriving at h_t is pushed through tanh
# (multiply by 1 - h_t^2), added into the gradients of W_xh, W_hh and b_h, and then sent to h_(t-1) through W_hh.
# The same weights are used at every step, so their gradients are **summed over all time steps**.


import os, glob, time, subprocess
import numpy as np
import matplotlib.pyplot as plt

def softmax(scores):
    shifted = np.exp(scores - scores.max())   # subtract max so exp doesn't overflow
    return shifted / shifted.sum()


class NumpyRNN:
    def __init__(self, input_size, hidden_size, output_size, seed=0):
        rng = np.random.default_rng(seed)
        self.hidden_size = hidden_size
        self.params = {
            "W_xh": rng.normal(0, np.sqrt(1 / input_size), (hidden_size, input_size)),
            "W_hh": rng.normal(0, np.sqrt(1 / hidden_size), (hidden_size, hidden_size)),
            "b_h": np.zeros(hidden_size),
            "W_hy": rng.normal(0, np.sqrt(1 / hidden_size), (output_size, hidden_size)),
            "b_y": np.zeros(output_size),
        }

    def forward(self, sequence):
        p = self.params
        hidden_state = np.zeros(self.hidden_size)
        hidden_states = [hidden_state]                       # hidden_states[t] = h_t, h_0 = zeros
        for input_frame in sequence:
            hidden_state = np.tanh(p["W_xh"] @ input_frame + p["W_hh"] @ hidden_state + p["b_h"])
            hidden_states.append(hidden_state)
        scores = p["W_hy"] @ hidden_state + p["b_y"]         # classify from the last hidden state
        return scores, hidden_states

    def loss(self, sequence, label):
        scores, _ = self.forward(sequence)
        return -np.log(softmax(scores)[label] + 1e-12)

    def loss_and_gradients(self, sequence, label, truncate_steps=None):
        p = self.params
        scores, hidden_states = self.forward(sequence)
        probabilities = softmax(scores)
        loss = -np.log(probabilities[label] + 1e-12)
        grads = {name: np.zeros_like(value) for name, value in p.items()}

        # output layer
        d_scores = probabilities.copy()
        d_scores[label] -= 1                                 # softmax + cross-entropy gradient
        grads["W_hy"] = np.outer(d_scores, hidden_states[-1])
        grads["b_y"] = d_scores
        d_hidden = p["W_hy"].T @ d_scores                    # gradient arriving at h_T

        # backpropagation through time
        sequence_length = len(sequence)
        self.hidden_gradient_norms = np.zeros(sequence_length)
        for t in reversed(range(sequence_length)):
            if truncate_steps is not None and t < sequence_length - truncate_steps:
                break                                        # truncated BPTT stops early
            self.hidden_gradient_norms[t] = np.linalg.norm(d_hidden)
            h_t, h_previous = hidden_states[t + 1], hidden_states[t]
            d_pre_activation = d_hidden * (1 - h_t ** 2)     # back through tanh
            grads["W_xh"] += np.outer(d_pre_activation, sequence[t])
            grads["W_hh"] += np.outer(d_pre_activation, h_previous)
            grads["b_h"] += d_pre_activation
            d_hidden = p["W_hh"].T @ d_pre_activation        # send gradient to h_(t-1)
        return loss, grads, probabilities


demo_rnn = NumpyRNN(input_size=13, hidden_size=64, output_size=10)
for name, value in demo_rnn.params.items():
    print(f"{name:5s} shape {value.shape}")
print("Total parameters:", sum(value.size for value in demo_rnn.params.values()))


# ## 2. Numerical gradient check
# For every single weight w, nudge it up and down by a tiny epsilon and measure the loss:
#
# numerical gradient = (L(w + eps) - L(w - eps)) / (2 eps)
#
# If BPTT is correct, this matches the analytic gradient almost exactly. We use the relative error
# ||analytic - numerical|| / (||analytic|| + ||numerical||): below about 1e-7 means correct.
# We also run the check on **truncated BPTT (only the last 2 steps)** to show the check really catches a wrong gradient.


def gradient_check(model, sequence, label, epsilon=1e-5, truncate_steps=None):
    _, analytic_grads, _ = model.loss_and_gradients(sequence, label, truncate_steps=truncate_steps)
    relative_errors = {}
    for name, param in model.params.items():
        numerical_grad = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original_value = param[index]
            param[index] = original_value + epsilon
            loss_plus = model.loss(sequence, label)
            param[index] = original_value - epsilon
            loss_minus = model.loss(sequence, label)
            param[index] = original_value                  # restore
            numerical_grad[index] = (loss_plus - loss_minus) / (2 * epsilon)
        difference = np.linalg.norm(analytic_grads[name] - numerical_grad)
        relative_errors[name] = difference / (np.linalg.norm(analytic_grads[name]) + np.linalg.norm(numerical_grad) + 1e-12)
    return relative_errors, analytic_grads, numerical_grad


check_rng = np.random.default_rng(7)
check_sequence = check_rng.normal(size=(8, 3))      # 8 time steps, 3 features
check_label = 2
check_model = NumpyRNN(input_size=3, hidden_size=5, output_size=4, seed=1)

full_errors, analytic_grads, _ = gradient_check(check_model, check_sequence, check_label)
truncated_errors, _, _ = gradient_check(check_model, check_sequence, check_label, truncate_steps=2)

print(f"{'Parameter':6s} {'Full BPTT rel. error':>22s} {'Truncated (2 steps)':>22s}")
for name in check_model.params:
    print(f"{name:6s} {full_errors[name]:>22.2e} {truncated_errors[name]:>22.2e}")
print("\nFull BPTT passes:", all(error < 1e-7 for error in full_errors.values()))

# side-by-side for a few entries of W_hh
epsilon = 1e-5
print("\nW_hh entries   analytic        numerical")
for index in [(0, 0), (1, 3), (4, 2)]:
    param = check_model.params["W_hh"]
    original_value = param[index]
    param[index] = original_value + epsilon; loss_plus = check_model.loss(check_sequence, check_label)
    param[index] = original_value - epsilon; loss_minus = check_model.loss(check_sequence, check_label)
    param[index] = original_value
    print(f"  {str(index):10s} {analytic_grads['W_hh'][index]: .8f}   {(loss_plus - loss_minus) / (2 * epsilon): .8f}")


# ## 3. Spoken digits: prepare MFCC sequences
# Free Spoken Digit Dataset: 3,000 recordings (8 kHz) of the digits 0-9, 6 speakers x 10 digits x 50 repetitions.
# File names look like `7_jackson_32.wav` (digit, speaker, repetition).
#
# Each recording becomes an **MFCC sequence**: 13 coefficients per 16 ms frame (n_fft 256, hop 128), so a 0.5 s
# recording is about 31 time steps. Every MFCC coefficient is standardized with the train-set mean and std.
#
# Split by repetition number (the dataset's standard split): **0-4 test** (300), **5-9 validation** (300), **10-49 train** (2,400).


import warnings
warnings.filterwarnings("ignore")
import librosa

if not os.path.exists("free-spoken-digit-dataset"):
    subprocess.run(["git", "clone", "-q", "--depth", "1",
                    "https://github.com/Jakobovski/free-spoken-digit-dataset"], check=True)

recording_paths = sorted(glob.glob("free-spoken-digit-dataset/recordings/*.wav"))
print("Recordings:", len(recording_paths))

def recording_to_mfcc(path):
    audio, sample_rate = librosa.load(path, sr=8000)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13, n_fft=256, hop_length=128, n_mels=40)
    return mfcc.T.astype(np.float64)                   # (time steps, 13)

splits = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}
for path in recording_paths:
    digit, speaker, repetition = os.path.basename(path)[:-4].split("_")
    repetition = int(repetition)
    split_name = "test" if repetition < 5 else "val" if repetition < 10 else "train"
    sequences, labels, speakers = splits[split_name]
    sequences.append(recording_to_mfcc(path))
    labels.append(int(digit))
    speakers.append(speaker)

# standardize each coefficient with train statistics only
all_train_frames = np.concatenate(splits["train"][0])
mfcc_mean, mfcc_std = all_train_frames.mean(axis=0), all_train_frames.std(axis=0)

train_sequences = [(sequence - mfcc_mean) / mfcc_std for sequence in splits["train"][0]]
val_sequences = [(sequence - mfcc_mean) / mfcc_std for sequence in splits["val"][0]]
test_sequences = [(sequence - mfcc_mean) / mfcc_std for sequence in splits["test"][0]]
train_targets, val_targets, test_targets = (np.array(splits[name][1]) for name in ("train", "val", "test"))
test_speakers = np.array(splits["test"][2])

# save the prepared MFCC sequences
np.savez("fsdd_mfcc_prepared.npz",
         train_sequences=np.array(train_sequences, dtype=object), train_labels=train_targets,
         val_sequences=np.array(val_sequences, dtype=object), val_labels=val_targets,
         test_sequences=np.array(test_sequences, dtype=object), test_labels=test_targets,
         mfcc_mean=mfcc_mean, mfcc_std=mfcc_std)

sequence_lengths = [len(sequence) for sequence in train_sequences]
print(f"Train {len(train_sequences)} | Val {len(val_sequences)} | Test {len(test_sequences)}")
print("Speakers:", sorted(set(splits["train"][2])))
print(f"Sequence length (time steps): min {min(sequence_lengths)}, mean {np.mean(sequence_lengths):.1f}, "
      f"max {max(sequence_lengths)}")
print("One sequence shape:", train_sequences[0].shape)
print("Train digit counts:", np.bincount(train_targets).tolist())


figure, axes = plt.subplots(2, 5, figsize=(14, 5))
for digit, axis in enumerate(axes.flatten()):
    example_index = int(np.where(train_targets == digit)[0][0])
    axis.imshow(train_sequences[example_index].T, aspect="auto", origin="lower", cmap="magma")
    axis.set_title(f"digit {digit} ({len(train_sequences[example_index])} steps)")
    axis.set_xlabel("time step")
    axis.set_ylabel("MFCC")
plt.suptitle("Prepared MFCC sequences (standardized)")
plt.tight_layout()
plt.show()


# ## 4. Train the NumPy RNN
# - Hidden size 64, input 13 MFCCs, 10 output classes
# - One sequence at a time (no padding needed), gradients averaged over mini-batches of 32
# - **Gradient clipping** (global norm 5): stops exploding gradients through long sequences
# - **Adam** optimizer written in NumPy, learning rate 0.003, halved at epochs 20 and 30, 40 epochs in total


def evaluate_rnn(model, sequences, targets):
    total_loss, predictions = 0.0, []
    for sequence, label in zip(sequences, targets):
        scores, _ = model.forward(sequence)
        probabilities = softmax(scores)
        total_loss += -np.log(probabilities[label] + 1e-12)
        predictions.append(int(np.argmax(scores)))
    predictions = np.array(predictions)
    return total_loss / len(targets), (predictions == targets).mean(), predictions


rnn_model = NumpyRNN(input_size=13, hidden_size=64, output_size=10, seed=0)
learning_rate, batch_size, number_of_epochs, clip_norm = 0.003, 32, 40, 5.0
beta1, beta2, adam_epsilon = 0.9, 0.999, 1e-8
adam_m = {name: np.zeros_like(value) for name, value in rnn_model.params.items()}
adam_v = {name: np.zeros_like(value) for name, value in rnn_model.params.items()}
adam_step = 0
shuffle_rng = np.random.default_rng(0)
rnn_history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

for epoch in range(1, number_of_epochs + 1):
    epoch_start = time.time()
    if epoch in (21, 31):
        learning_rate /= 2                                 # step decay: smaller steps once training settles
    order = shuffle_rng.permutation(len(train_sequences))
    running_loss, running_correct = 0.0, 0

    for batch_start in range(0, len(order), batch_size):
        batch_indices = order[batch_start:batch_start + batch_size]
        batch_grads = {name: np.zeros_like(value) for name, value in rnn_model.params.items()}
        for index in batch_indices:
            loss, grads, probabilities = rnn_model.loss_and_gradients(train_sequences[index], train_targets[index])
            running_loss += loss
            running_correct += int(np.argmax(probabilities) == train_targets[index])
            for name in batch_grads:
                batch_grads[name] += grads[name] / len(batch_indices)

        # gradient clipping by global norm
        global_norm = np.sqrt(sum(np.sum(g ** 2) for g in batch_grads.values()))
        if global_norm > clip_norm:
            for name in batch_grads:
                batch_grads[name] *= clip_norm / global_norm

        # Adam update
        adam_step += 1
        for name, param in rnn_model.params.items():
            adam_m[name] = beta1 * adam_m[name] + (1 - beta1) * batch_grads[name]
            adam_v[name] = beta2 * adam_v[name] + (1 - beta2) * batch_grads[name] ** 2
            m_hat = adam_m[name] / (1 - beta1 ** adam_step)
            v_hat = adam_v[name] / (1 - beta2 ** adam_step)
            param -= learning_rate * m_hat / (np.sqrt(v_hat) + adam_epsilon)

    train_loss, train_accuracy = running_loss / len(order), running_correct / len(order)
    val_loss, val_accuracy, _ = evaluate_rnn(rnn_model, val_sequences, val_targets)
    for key, value in zip(rnn_history, (train_loss, train_accuracy, val_loss, val_accuracy)):
        rnn_history[key].append(value)
    print(f"Epoch {epoch:2d} | train loss {train_loss:.3f}, acc {train_accuracy:.3f} "
          f"| val loss {val_loss:.3f}, acc {val_accuracy:.3f} | {time.time() - epoch_start:.1f}s")


# ## 5. Evaluation


epochs = range(1, number_of_epochs + 1)
figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(12, 4))
loss_axis.plot(epochs, rnn_history["train_loss"], label="Train")
loss_axis.plot(epochs, rnn_history["val_loss"], label="Validation")
loss_axis.set_title("Loss")
accuracy_axis.plot(epochs, rnn_history["train_accuracy"], label="Train")
accuracy_axis.plot(epochs, rnn_history["val_accuracy"], label="Validation")
accuracy_axis.set_title("Accuracy")
for axis in (loss_axis, accuracy_axis):
    axis.set_xlabel("Epoch")
    axis.legend()
plt.tight_layout()
plt.show()

test_loss, test_accuracy, test_predictions = evaluate_rnn(rnn_model, test_sequences, test_targets)
print(f"Test loss {test_loss:.3f} | Test accuracy {test_accuracy:.4f}")

confusion_matrix = np.zeros((10, 10), dtype=int)
for true_label, predicted_label in zip(test_targets, test_predictions):
    confusion_matrix[true_label, predicted_label] += 1

plt.figure(figsize=(6.5, 5.5))
plt.imshow(confusion_matrix, cmap="Blues")
plt.xticks(range(10))
plt.yticks(range(10))
plt.xlabel("Predicted digit")
plt.ylabel("True digit")
plt.title("NumPy RNN - confusion matrix (test)")
for row in range(10):
    for col in range(10):
        if confusion_matrix[row, col]:
            plt.text(col, row, confusion_matrix[row, col], ha="center", va="center",
                     color="white" if confusion_matrix[row, col] > 15 else "black")
plt.colorbar()
plt.tight_layout()
plt.show()

print("Per-speaker test accuracy:")
for speaker in sorted(set(test_speakers)):
    speaker_mask = test_speakers == speaker
    print(f"  {speaker:9s} {(test_predictions[speaker_mask] == test_targets[speaker_mask]).mean():.3f}")


# ## 6. Hidden-state evolution
# For two test recordings we plot:
# 1. The input MFCC sequence
# 2. The 64 hidden units over time (each row is one unit, colour = its value between -1 and 1)
# 3. The class probabilities if the model had to answer **at every time step** (output layer applied to each h_t).
#    This shows the evidence for the right digit building up as more of the word is heard.
# 4. The size of the gradient arriving at each h_t during BPTT, going backwards from the last step.


examples_to_show = [int(np.where(test_targets == digit)[0][0]) for digit in (3, 8)]

figure, axes = plt.subplots(4, 2, figsize=(14, 12), gridspec_kw={"height_ratios": [1, 2, 1.3, 1]})
for column, example_index in enumerate(examples_to_show):
    sequence, label = test_sequences[example_index], test_targets[example_index]
    scores, hidden_states = rnn_model.forward(sequence)
    hidden_matrix = np.array(hidden_states[1:]).T                     # (64 units, T)
    step_probabilities = np.array([softmax(rnn_model.params["W_hy"] @ h + rnn_model.params["b_y"])
                                   for h in hidden_states[1:]])        # (T, 10)
    rnn_model.loss_and_gradients(sequence, label)
    gradient_norms = rnn_model.hidden_gradient_norms

    axes[0, column].imshow(sequence.T, aspect="auto", origin="lower", cmap="magma")
    axes[0, column].set_title(f"Test recording: true digit {label}, predicted {np.argmax(scores)} "
                              f"(speaker: {test_speakers[example_index]})")
    axes[0, column].set_ylabel("MFCC")

    image = axes[1, column].imshow(hidden_matrix, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, column].set_ylabel("hidden unit")
    plt.colorbar(image, ax=axes[1, column], fraction=0.03)

    for digit in range(10):
        is_true = digit == label
        axes[2, column].plot(step_probabilities[:, digit], linewidth=3 if is_true else 1,
                             color="black" if is_true else None, alpha=1 if is_true else 0.5,
                             label=f"digit {digit}" + (" (true)" if is_true else ""))
    axes[2, column].set_ylabel("P(class) if stopped here")
    axes[2, column].set_ylim(0, 1.02)
    axes[2, column].legend(fontsize=7, ncol=5, loc="upper left")

    axes[3, column].semilogy(gradient_norms, marker="o", markersize=3)
    axes[3, column].set_ylabel("||dL/dh_t|| (log)")
    axes[3, column].set_xlabel("time step")

for row in range(3):
    for column in range(2):
        axes[row, column].set_xlim(-0.5, len(test_sequences[examples_to_show[column]]) - 0.5)
plt.tight_layout()
plt.show()

print("Gradient size at the first step vs the last step (how much it shrinks going back in time):")
for example_index in examples_to_show:
    rnn_model.loss_and_gradients(test_sequences[example_index], test_targets[example_index])
    norms = rnn_model.hidden_gradient_norms
    print(f"  digit {test_targets[example_index]}: last step {norms[-1]:.2e}, first step {norms[0]:.2e}, "
          f"ratio {norms[0] / norms[-1]:.1e}")


# ## 7. Results and discussion
# - **Gradient check:** full BPTT matches the numerical gradient with relative errors around 1e-10 for every weight.
#   Truncated BPTT (last 2 steps only) is off by 20-50% on the recurrent weights W_xh, W_hh, b_h, while W_hy and b_y
#   (not recurrent) still match. So the check really detects missing time steps.
# - **Spoken digits:** 90.3% test accuracy with only 5,642 parameters and a plain tanh RNN written in NumPy
#   (random guessing = 10%). Training accuracy reaches 99%, so there is some overfitting; the learning-rate halving at
#   epochs 20 and 30 calms the noisy validation curve.
# - **Confusions:** digit 8 is the hardest (20/30): it is confused with 3 and 6, which share sounds ("ei" in eight/three,
#   short vowel + consonant in six). Speaker yweweler is easiest (98%), jackson and nicolas hardest (84%).
# - **Hidden-state evolution:** the per-step probability plot shows the RNN changing its mind as it hears more.
#   For the "eight" recording it leans towards 3 in the middle of the vowel and only switches to 8 at the final
#   "t" sound, near the last steps. The hidden units settle into a stable pattern once the word is recognised.
# - **Vanishing gradients:** the gradient reaching h_t shrinks by about 1,000x going from the last to the first time step.
#   Early frames barely influence learning, which is the main weakness of vanilla RNNs and why LSTMs/GRUs were invented.
