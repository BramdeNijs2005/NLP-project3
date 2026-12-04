# Here we load our dataset
import kagglehub
import pandas as pd
import os
import shutil
from preprocessing import preprocess_data
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
import numpy as np

def make_cross_folds(df, n=5, seed=42):
    X = np.zeros((len(df), 1))
    y = df.drop(columns=["text", "example_very_unclear"]).values

    skf = MultilabelStratifiedKFold(
        n_splits=n,
        shuffle=True,
        random_state=seed
    )

    folds = []

    for train_idx, val_idx in skf.split(X, y):
        folds.append({
            "train": train_idx,
            "val": val_idx
        })

    return folds




def get_dataset():

    if os.path.exists("../data/train_dataset.csv"):
        training_df = pd.read_csv("../data/train_dataset.csv")
        validation_df = pd.read_csv("../data/val_dataset.csv")
        testing_df = pd.read_csv("../data/test_dataset.csv")
        return training_df, validation_df, testing_df
    else:
        if not os.path.exists(f"../data/full_dataset/goemotions_1.csv"):
            path = kagglehub.dataset_download(
                "debarshichanda/goemotions",
                path="data/full_dataset/",
                output_dir="../data"
            )
            # Move full_dataset one level up
            destination = "../data/full_dataset"

            if os.path.exists(destination):
                shutil.rmtree(destination)

            shutil.move(path, destination)

            # Remove .complete directory
            complete_dir = "../data/.complete"

            if os.path.exists(complete_dir):
                shutil.rmtree(complete_dir)

            data_dir = "../data/data"

            if os.path.exists(data_dir):
                shutil.rmtree(data_dir)


        path_to_set_1 = "../data/full_dataset/goemotions_1.csv"
        path_to_set_2 = "../data/full_dataset/goemotions_2.csv"
        path_to_set_3 = "../data/full_dataset/goemotions_3.csv"
        paths = [path_to_set_1, path_to_set_2, path_to_set_3]

        dataset = pd.concat(
            [pd.read_csv(path, delimiter=',') for path in paths],
            ignore_index=True
        )

        dataset = dataset.loc[
            dataset["example_very_unclear"] == False,
            ["text", "example_very_unclear", "admiration",
             "amusement", "anger", "annoyance", "approval", "caring",
             "confusion", "curiosity", "desire", "disappointment",
             "disapproval", "disgust", "embarrassment", "excitement",
             "fear", "gratitude", "grief", "joy", "love", "nervousness",
             "optimism", "pride", "realization", "relief", "remorse",
             "sadness", "surprise", "neutral"]
        ].copy()

        dataset.to_csv("../data/full_dataset/full_dataset.csv", index=False)

        return preprocess_data(dataset)


if __name__ == "__main__":
    training_df, val_df, test_df = get_dataset()

    random_comments = training_df.sample(
        n=min(100, len(training_df)),
        random_state=42
    )

    for i, text in enumerate(random_comments["text"], start=1):
        print(f"{i}. {text}\n")

    random_comments = training_df.sample(
        n=min(100, len(training_df)),
        random_state=42
    )

    random_comments[["text"]].to_csv(
        "../data/random_comments.csv",
        index=False
    )