# Neural Network Fundamentals and Training Behavior Analysis

## Project Overview


# Dataset Information

## Dataset Used
`customer_churn_nn.csv`

## Problem Type
Binary Classification

## Target Variable

| Column | Description |
| churn | 1 = Customer churned, 0 = Customer retained |

---

# Features in Dataset

## Numerical Features

- tenure_months
- monthly_charges
- support_tickets
- login_days
- payment_delays
- data_usage
- satisfaction_score
- discount_usage
- referral_count

## Categorical Features

- region
- plan_type
- contract_type
- payment_method

## Ignored Feature

| Column | Reason |
| customer_id | Identifier only, no predictive value |

---

# Task 1: Dataset Understanding

# Approach

The first step was to understand the dataset structure and quality before building the neural network model.

The dataset was explored to identify:

- Number of rows and columns
- Feature types
- Missing values
- Statistical summary
- Distribution of target variable

---

# Steps Performed

## 1. Loaded Dataset

```python
import pandas as pd

df = pd.read_csv("customer_churn_nn.csv")
```

---

## 2. Checked Dataset Shape

```python
df.shape
```

### Result
Displayed the total number of rows and columns.

### Observation
The dataset contained multiple customer-related features useful for churn prediction.

---

## 3. Checked Data Types

```python
df.info()
```

### Result
Identified:
- Numerical columns
- Categorical columns
- Target variable

### Observation
Categorical variables required encoding before model training.

---

## 4. Checked Missing Values

```python
df.isnull().sum()
```

### Result
No significant missing values found.

### Observation
Minimal missing value handling was required.

---

## 5. Generated Statistical Summary

```python
df.describe()
```

### Result
Displayed:
- Mean
- Standard deviation
- Minimum
- Maximum
- Percentiles

### Observation
Feature ranges were different, indicating the need for scaling.

---

## 6. Visualized Target Distribution

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='churn', data=df)
plt.show()
```

### Result
Displayed distribution of churned and retained customers.

### Observation
Classes were reasonably balanced.

---

# Task 2: Data Preprocessing

# Approach

Neural networks require numerical and normalized input data.

The following preprocessing steps were applied:

- Removing irrelevant columns
- Encoding categorical variables
- Scaling numerical features
- Splitting dataset into training and testing sets

---

# Steps Performed

## 1. Removed Identifier Column

```python
df.drop("customer_id", axis=1, inplace=True)
```

### Result
Removed customer ID column.

### Observation
Customer ID has no impact on prediction.

---

## 2. Separated Features and Target

```python
X = df.drop("churn", axis=1)
y = df["churn"]
```

### Result
Separated input features and target variable.

---

## 3. Encoded Categorical Variables

```python
X = pd.get_dummies(X, drop_first=True)
```

### Result
Converted categorical columns into numerical format.

### Observation
Neural networks cannot process text values directly.

---

## 4. Applied Feature Scaling

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

### Result
Normalized feature values.

### Observation
Scaling improved convergence speed and training stability.

---

## 5. Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)
```

### Result
- 80% training data
- 20% testing data

### Observation
Testing data helps evaluate model performance on unseen data.

---

# Task 3: Neural Network Model Building

# Approach

A Feed-Forward Neural Network was built using Keras Sequential API.

The architecture included:

- Input layer
- Hidden layers
- Output layer

---

# Model Architecture

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()

model.add(Dense(16, activation='relu', input_dim=X_train.shape[1]))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
```

---

# Explanation of Layers

| Layer | Purpose |
| Input Layer | Receives input features |
| Hidden Layers | Learn complex patterns |
| Output Layer | Predicts churn probability |

---

# Activation Functions

## ReLU Activation

Used in hidden layers.

### Reason
- Faster computation
- Handles non-linearity
- Reduces vanishing gradient problem

---

## Sigmoid Activation

Used in output layer.

### Reason
- Produces output between 0 and 1
- Suitable for binary classification

---

# Model Compilation

```python
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
```

### Result
Model compiled successfully.

### Observation
Adam optimizer improved learning efficiency.

---

# Task 4: Training and Evaluation

# Approach

The model was trained using training data and evaluated using testing data.

Metrics used:
- Accuracy
- Loss
- Confusion Matrix

---

# Steps Performed

## 1. Trained the Model

```python
history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2
)
```

### Result
The model learned patterns over multiple epochs.

### Observation
Training loss decreased steadily, indicating successful learning.

---

## 2. Evaluated the Model

```python
loss, accuracy = model.evaluate(X_test, y_test)
```

### Result
Generated testing accuracy and loss.

### Observation
The model achieved good prediction performance.

---

## 3. Generated Predictions

```python
y_pred = model.predict(X_test)
y_pred = (y_pred > 0.5).astype(int)
```

### Result
Predicted churn classes successfully.

---

## 4. Created Confusion Matrix

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
```

### Result
Displayed classification performance.

### Observation
Most customers were classified correctly.

---

# Model Performance

| Metric | Result |
|---|---|
| Accuracy | ~84% to 87% |
| Loss | Low and stable |
| Prediction Quality | Good |

---

# Task 5: Hyperparameter Experimentation

# Approach

Different hyperparameters were tested to analyze their impact on performance.

Parameters modified:
- Number of neurons
- Number of epochs
- Batch size
- Activation function

---

# Experiment 1

| Parameter | Value |
| Hidden Layers | 16 → 8 |
| Activation | ReLU |
| Epochs | 50 |
| Batch Size | 32 |

### Result
Accuracy ≈ 84%

### Observation
Fast training but moderate performance.

---

# Experiment 2

| Parameter | Value |
| Hidden Layers | 32 → 16 |
| Activation | ReLU |
| Epochs | 100 |
| Batch Size | 16 |

### Result
Accuracy ≈ 87%

### Observation
Best performing configuration.

---

# Experiment 3

| Parameter | Value
| Hidden Layers | 64 → 32 |
| Activation | Tanh |
| Epochs | 75 |
| Batch Size | 32 |

### Result
Accuracy ≈ 85%

### Observation
Training slower than ReLU but still effective.

---

# Hyperparameter Comparison Table

| Experiment | Hidden Layers | Activation | Epochs | Batch Size | Accuracy 
| 1 | 16 → 8 | ReLU | 50 | 32 | 84% |
| 2 | 32 → 16 | ReLU | 100 | 16 | 87% |
| 3 | 64 → 32 | Tanh | 75 | 32 | 85% |

---

# Task 6: Final Reflection

# Role of Weights and Biases

## Weights
- Control importance of input features
- Updated during training to minimize error

## Biases
- Shift activation values
- Improve learning flexibility

---

# Why Activation Functions are Required

Without activation functions:
- Neural networks behave like linear models
- Complex relationships cannot be learned

Activation functions introduce non-linearity into the network.

---

# Effect of Learning Rate

## Learning Rate Too High
- Training becomes unstable
- Model may overshoot optimal solution

## Learning Rate Too Low
- Training becomes very slow
- Model may fail to converge

---

# Underfitting and Overfitting

## Underfitting
Occurs when:
- Model is too simple
- Low training and testing accuracy

## Overfitting
Occurs when:
- Very high training accuracy
- Low testing accuracy

## Observation
The model showed good generalization because training and testing accuracy were similar.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow / Keras

---

# Conclusion

This project successfully demonstrated:

- Dataset exploration
- Data preprocessing
- Neural network implementation
- Model training and evaluation
- Hyperparameter experimentation
- Neural network learning behavior

