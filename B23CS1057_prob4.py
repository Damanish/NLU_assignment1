import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score


# General settings
DATA_PATH = "data.csv"
TEXT_COLUMN = "Text"
CATEGORY_COLUMN = "Category"
CATEGORIES_TO_USE = ["sport", "politics"]

# Change to set train-test split ratio
TEST_SIZE = 0.2
RANDOM_STATE = 42


#Function to preprocess the input data
def preprocess_data():
    df = pd.read_csv(DATA_PATH)

    df = df[df[CATEGORY_COLUMN].isin(CATEGORIES_TO_USE)]
    df = df.dropna(subset=[TEXT_COLUMN, CATEGORY_COLUMN])

    print("Dataset size after filtering:", df.shape)
    print("Category distribution:\n", df[CATEGORY_COLUMN].value_counts())

    return df


#Function to train for any model
def train_model(model, X_train_vec, y_train):
    model.fit(X_train_vec, y_train)
    return model


#Function to test the model
def evaluate_model(model, X_test_vec, y_test):
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    return acc


#Main Script to perform all the steps

#First call the preprocess_data function to make our final input data
df = preprocess_data()


# Split data into train-test split
X = df[TEXT_COLUMN]
y = df[CATEGORY_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTrain size:", len(X_train))
print("Test size:", len(X_test))


# Feature representation options
feature_extractors = {
    "Bag_of_Words": CountVectorizer(),
    "TF_IDF": TfidfVectorizer(),
    "Ngram_(1,2)": CountVectorizer(ngram_range=(1, 2))
}


# Model options
models = {
    "Naive_Bayes": MultinomialNB(),
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(max_iter=5000)
}


# Training and testing loop
results = []

for feature_name, vectorizer in feature_extractors.items():

    print("\n" + "="*60)
    print(f"Feature Representation: {feature_name}")
    print("="*60)

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    #For each model call the train and test loops
    for model_name, model in models.items():

        print("\n------------------------------")
        print(f"Model: {model_name}")
        print("------------------------------")

        #Calling the train function for the model
        trained_model = train_model(model, X_train_vec, y_train)
        #Calling the test function for the model
        acc = evaluate_model(trained_model, X_test_vec, y_test)

        print("Overall Accuracy:", round(acc, 4))

        results.append({
            "Feature": feature_name,
            "Model": model_name,
            "Accuracy": acc
        })


# Final Table
results_df = pd.DataFrame(results)
print("\n\nFinal Comparison Table:")
print(results_df.sort_values(by="Accuracy", ascending=False))
