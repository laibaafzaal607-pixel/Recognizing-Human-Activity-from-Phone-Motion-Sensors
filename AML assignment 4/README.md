# Assignment No. 04 – Applied Machine Learning

# Recognizing Human Activity from Phone Motion Sensors

**Course:** Applied Machine Learning  
**Semester:** Fall 2026  
**Assignment:** 04  
**Submission Deadline:** 26 November 2026

## Group Members

- **Muhammad Ali**
- **Laiba Afzaal**

---

## 1. Project Overview

Human Activity Recognition (HAR) is a machine learning application that identifies human physical activities using motion sensor data collected from smartphones or wearable devices.

Modern smartphones contain sensors such as accelerometers and gyroscopes. These sensors continuously measure body movement, acceleration, and angular velocity. By analyzing these measurements, a machine learning model can recognize activities such as walking, sitting, standing, and lying down.

In this project, we develop a deep learning-based Human Activity Recognition system using manually implemented recurrent neural network components in PyTorch.

The system processes 2.56 seconds of smartphone motion sensor data, containing 128 time steps and 9 sensor signals, and predicts one of six human activities.

The main focus of this assignment is to implement the following neural network components from scratch:

- Recurrent Neural Network (RNN) Cell
- Long Short-Term Memory (LSTM) Cell
- Bidirectional LSTM (BiLSTM)
- Temporal Attention Mechanism

These components are combined to develop a complete HARNet model.

## 2. Project Objectives

The main objectives of this assignment are:

1. Load and prepare multichannel time-series sensor data.
2. Implement an RNN cell using its mathematical equations.
3. Implement an LSTM cell using input, forget, cell candidate, and output gates.
4. Develop an LSTM layer capable of processing sequential data.
5. Build a Bidirectional LSTM to capture information from both directions.
6. Implement a temporal attention mechanism to identify important time steps.
7. Train the complete HARNet model using PyTorch.
8. Evaluate the model using test accuracy, confusion matrix, and per-class accuracy.
9. Visualize attention weights to understand which moments are important for activity recognition.
10. Develop a user interface for making predictions using the trained model.

## 3. Dataset Description

This project uses the **Human Activity Recognition Using Smartphones Dataset** from the UCI Machine Learning Repository.

Dataset Link:

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

### Dataset Information

| Property | Description |
|---|---|
| Dataset Name | Human Activity Recognition Using Smartphones |
| Source | UCI Machine Learning Repository |
| Volunteers | 30 |
| Age Range | 19–48 years |
| Sampling Frequency | 50 Hz |
| Window Duration | 2.56 seconds |
| Time Steps | 128 |
| Sensor Signals | 9 |
| Activity Classes | 6 |
| Training Windows | 7,352 |
| Testing Windows | 2,947 |

### Sensor Signals

The dataset contains nine raw motion sensor signals.

**Body Acceleration:**
- body_acc_x
- body_acc_y
- body_acc_z

**Body Gyroscope:**
- body_gyro_x
- body_gyro_y
- body_gyro_z

**Total Acceleration:**
- total_acc_x
- total_acc_y
- total_acc_z

Each input sample contains 128 time steps across all nine sensor channels.

Therefore, the input shape is:

`(N, 128, 9)`

Where:
- N = Number of samples
- 128 = Time steps
- 9 = Sensor channels

**Important:** This assignment uses the nine raw sensor signals from the Inertial Signals folders, not the pre-engineered 561-feature dataset.

### Activity Classes

The model recognizes the following six activities:

| Label | Activity |
|---|---|
| 0 | WALKING |
| 1 | WALKING UPSTAIRS |
| 2 | WALKING DOWNSTAIRS |
| 3 | SITTING |
| 4 | STANDING |
| 5 | LAYING |

## 4. Project Architecture

The complete system follows this workflow:

1. Dataset Loading
2. Data Preprocessing
3. Recurrent Layer Implementation
4. BiLSTM Architecture
5. Temporal Attention
6. HARNet Classification
7. Model Training
8. Model Evaluation
9. Attention Visualization
10. Front-End Prediction

### Model Architecture

The proposed HARNet architecture consists of:

**Input Layer**

Receives sensor data with 128 time steps and 9 channels.

**Bidirectional LSTM**

Two independent LSTM layers process the input sequence:
- Forward LSTM processes the sequence from beginning to end.
- Backward LSTM processes the sequence from end to beginning.

Their outputs are concatenated at each time step.

Output shape:

`(B, 128, 128)`

**Temporal Attention Mechanism**

Attention calculates the importance of each time step in the input sequence.

It generates attention weights and combines the BiLSTM outputs into a context vector.

Context vector shape:

`(B, 128)`

**Fully Connected Layer**

The final linear layer converts the context vector into six classification scores (logits).

Output shape:

`(B, 6)`

### Complete Model Flow

```text
Input Sensor Data
   |
   v
128 Time Steps × 9 Signals
   |
   v
Bidirectional LSTM
   |
   v
128 Time Steps × 128 Features
   |
   v
Temporal Attention
   |
   v
Context Vector (128 Features)
   |
   v
Fully Connected Layer
   |
   v
6 Activity Classes
   |
   v
Predicted Human Activity
```

## 5. Implementation Details

All recurrent network components are implemented manually using PyTorch tensor operations.

The assignment does not allow the use of built-in recurrent layers such as:

- nn.RNN
- nn.LSTM
- nn.GRU
- nn.RNNCell
- nn.LSTMCell

Instead, the mathematical equations of each recurrent component are implemented directly.

### 5.1 RNN Cell

The RNN cell updates its hidden state using the current input and previous hidden state.

Mathematical equation:

`h_t = tanh(Wx_t + Uh_(t-1) + b)`

The RNN cell is implemented for comparison and analysis.

### 5.2 LSTM Cell

The LSTM cell uses four gates:

- Input Gate
- Forget Gate
- Cell Candidate
- Output Gate

The cell state and hidden state are updated using:

`c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t`

`h_t = o_t ⊙ tanh(c_t)`

The LSTM helps preserve important information across multiple time steps.

### 5.3 Bidirectional LSTM

The BiLSTM consists of two independent LSTM layers.

One processes the sequence forward, while the other processes it backward.

Their outputs are concatenated to provide information from both directions.

### 5.4 Attention Mechanism

The attention mechanism assigns different importance weights to different time steps.

It helps the network focus on the most useful portions of the sensor signal when predicting an activity.

The attention weights are normalized using Softmax, so their sum equals 1 for each input window.

## 6. Data Preprocessing

The following preprocessing steps are performed:

1. Load the nine raw sensor signals.
2. Load the activity labels and subject IDs.
3. Convert activity labels from 1–6 into 0–5.
4. Separate training, validation, and testing data.
5. Standardize all nine sensor channels.
6. Convert the processed arrays into PyTorch tensors.

### Validation Split

The assignment specifies the following four volunteers for validation:

`VAL_SUBJECTS = [3, 15, 25, 30]`

The validation set is separated by subject rather than randomly selecting individual windows.

This prevents overlapping sensor windows from the same person from appearing in both training and validation data.

### Standardization

Each sensor channel is standardized using:

`X_standardized = (X - mean) / standard_deviation`

The mean and standard deviation are calculated using training data only.

The same values are then applied to validation and testing data.

## 7. Model Training

The complete HARNet model is trained using the following configuration:

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Cross Entropy |
| Batch Size | 64 |
| Number of Epochs | 30 |
| Hidden Dimension | 64 |
| Input Channels | 9 |
| Sequence Length | 128 |
| Number of Classes | 6 |
| Gradient Clipping | 1.0 |
| Random Seed | 0 |

### Gradient Clipping

Gradient clipping is applied after backpropagation and before updating model parameters.

It limits the total gradient norm to 1.0 and helps prevent excessively large gradients during training.

### Model Saving

The model parameters from the epoch with the lowest validation loss are saved.

The saved model is then loaded for final testing.

## 8. Model Evaluation

After training, the model is evaluated using the separate test dataset.

The following evaluation metrics are calculated:

### 8.1 Test Accuracy

Measures the percentage of correctly classified test samples.

### 8.2 Confusion Matrix

A 6 × 6 confusion matrix is generated to show the relationship between actual and predicted activities.

Rows represent actual activities, while columns represent predicted activities.

### 8.3 Per-Class Accuracy

Measures the classification accuracy separately for each of the six activities.

### 8.4 Attention Analysis

Attention weights are analyzed to understand which time steps contribute most to the model's predictions.

The following visualizations are generated:

- Attention weights for one correctly classified sample from each activity.
- Average attention curves for all six activities.
- Mean maximum attention weight for each activity.

## 9. Results and Performance

The final results should be reported using the values generated by the trained model.

### Evaluation Summary

| Metric | Result |
|---|---|
| Test Accuracy | Add actual test accuracy |
| Total Test Samples | 2,947 |
| Correct Predictions | Add actual count |
| Incorrect Predictions | Add actual count |
| Best Validation Loss | Add actual value |
| Best Epoch | Add actual epoch |
| Trainable Parameters | 46,982 |

### Per-Class Accuracy

| Activity | Accuracy |
|---|---|
| Walking | Add result |
| Walking Upstairs | Add result |
| Walking Downstairs | Add result |
| Sitting | Add result |
| Standing | Add result |
| Laying | Add result |

### Required Result Visualizations

The project should include:

1. Example sensor signals for all six activities.
2. Training and validation loss curves.
3. Validation accuracy curve.
4. Test confusion matrix.
5. Attention visualization for individual activities.
6. Average attention curves for all six activities.

## 10. Project Directory Structure

The recommended repository structure is:

```text
AML_Ass4/
│
├── data/
│   └── UCI HAR Dataset/
│       ├── train/
│       ├── test/
│       └── activity_labels.txt
│
├── src/
│   ├── load_data.py
│   ├── plot_windows.py
│   ├── prepare.py
│   ├── layers.py
│   ├── model.py
│   ├── train.py
│   ├── metrics.py
│   └── test_model.py
│
├── results/
│   ├── figures/
│   ├── tables/
│   ├── analysis.md
│   └── best_harnet_model.pth
│
├── app/
│   └── application.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

**Note:** The dataset should not be uploaded to the public GitHub repository.

## 11. Requirements and Installation

### Software Requirements

- Python 3.10 or newer
- Visual Studio Code
- PyTorch
- NumPy
- Matplotlib
- Pandas
- Git (for version control)

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Open the downloaded project folder in VS Code.

### Step 2: Create a Virtual Environment

For Windows:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download the dataset from the UCI Machine Learning Repository.

Extract it into the `data/` directory.

Ensure that the folder contains the required training and testing Inertial Signals files.

### Step 5: Run the Project

Run the following command from the project root:

```bash
python src/prepare.py
```

Then train the model:

```bash
python src/train.py
```

Finally, evaluate the model:

```bash
python src/test_model.py
```

Run the front-end application using the command corresponding to the selected framework.

For example, if Streamlit is used:

```bash
streamlit run app/application.py
```

## 12. Front-End Application

The assignment also requires a web-based interface for interacting with the trained HARNet model.

The interface should allow users to:

1. Select a test window or upload a CSV file.
2. Provide sensor data containing 128 rows and 9 columns.
3. View the nine sensor signals.
4. Predict the human activity.
5. View the probabilities of all six activities.
6. Display the attention weights over time.

The application uses the trained model to generate predictions and visualize the model's attention.

## 13. Analysis and Observations

The project includes an analysis of the following questions:

- Why is validation data separated by volunteers instead of randomly selecting windows?
- Which two activities are confused most frequently?
- Why is LAYING generally easier to recognize?
- Is attention more concentrated during moving or stationary activities?
- Why is a bidirectional LSTM suitable for this activity recognition task?
- How does an LSTM preserve information better than a plain RNN?
- Why is gradient clipping important during training?

These questions help explain the model's behavior and the importance of recurrent neural networks in time-series classification.

## 14. GitHub Repository

The final project repository should contain:

- Complete source code.
- README documentation.
- Model implementation.
- Training and evaluation scripts.
- Result figures and tables.
- Analysis report.
- Front-end application.
- Meaningful commits from both group members.

The repository should be public as required by the assignment.

**GitHub Repository:** Add your repository link here.

**Project Blog:** Add your blog link here.

## 15. Conclusion

This project demonstrates the application of deep learning techniques for recognizing human activities using smartphone motion sensor data.

By manually implementing RNN, LSTM, BiLSTM, and temporal attention components in PyTorch, the project provides practical experience in understanding recurrent neural network architectures.

The HARNet model processes nine sensor signals over 128 time steps and classifies six human activities.

The evaluation process uses test accuracy, confusion matrices, per-class accuracy, and attention visualizations to assess the model's performance.

This project demonstrates how time-series deep learning can be used in practical applications such as fitness tracking, activity monitoring, wearable devices, and health-related monitoring systems.

---

## 16. Group Information

**Assignment No.:** 04  
**Course:** Applied Machine Learning  
**Semester:** Fall 2026

**Submitted By:**

1. Muhammad Ali
2. Laiba Afzaal

**End of README**
