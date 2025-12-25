# 1. Importing Necessary Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# 2. Loading the Dataset
try:
    # We use train.csv which contains the data and the survival label.
    data = pd.read_csv('train.csv')
except FileNotFoundError:
    print("Error: train.csv not found. Please download it from the Kaggle Titanic competition page.")
    exit()

# --- 3. Data Cleaning and Feature Engineering ---
# The process of preparing raw data for the machine learning model.

# Convert 'Sex' feature to a numerical format (0 for male, 1 for female)
# Machine learning models work with numbers, not text.
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})

# Fill missing 'Age' values with the mean age of all passengers.
# This is a common strategy to handle missing data.
data['Age'] = data['Age'].fillna(data['Age'].mean())

# --- 4. Feature Selection ---
# Selecting the most relevant features to train our model.

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch']
X = data[features]
y = data['Survived'] # This is our target variable (what we want to predict).

# --- 5. Splitting the Data ---
# We split the data into a training set (to teach the model) and a testing set (to evaluate it).
# 80% for training, 20% for testing.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 6. Model Training ---
# We use a RandomForestClassifier, a powerful and popular model for classification tasks.
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- 7. Model Evaluation ---
# We check how well our model performs on the data it has never seen before (the test set).
accuracy = model.score(X_test, y_test)
print(f"Model Accuracy on Test Data: {accuracy * 100:.2f}%")

# --- 8. Making a Prediction on a New Sample ---
# Let's predict the survival of a hypothetical passenger.
# To avoid warnings, we create a DataFrame with the same feature names as our training data.
hypothetical_passenger = pd.DataFrame({
    'Pclass': [1],      # 1st Class
    'Sex': [1],         # Female
    'Age': [25],        # 25 years old
    'SibSp': [0],       # No siblings/spouses aboard
    'Parch': [0]        # No parents/children aboard
})

prediction = model.predict(hypothetical_passenger)

if prediction[0] == 1:
    print("Prediction for the hypothetical passenger: Survived")
else:
    print("Prediction for the hypothetical passenger: Did not survive")
