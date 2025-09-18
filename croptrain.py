import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

import pickle



# Load dataset

df = pd.read_csv("datasets/crop_recommendation.csv")



# Features and labels

X = df.drop("label", axis=1)

y = df["label"]



# Split into train and test

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)



# Train model

model = RandomForestClassifier()

model.fit(X_train, y_train)



# Save the model

with open("models/crop_recommendation.pkl", "wb") as f:

    pickle.dump(model, f)



print("Model trained and saved successfully.")