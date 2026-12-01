import re
from sklearn.model_selection import train_test_split


def remove_sarcasm(text):
    return re.compile(r"(?<!\S)/s(?![\w/])").sub("sarcastic", text)



def split_data(df, train=0.7, val=0.15, test=0.15, random_state=42):
    assert abs(train + val + test - 1.0) < 1e-8, "Splits must sum to 1."

    train_df, temp_df = train_test_split(
        df,
        test_size=(val + test),
        random_state=random_state,
        shuffle=True
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=test / (val + test),
        random_state=random_state,
        shuffle=True
    )

    return train_df, val_df, test_df

def preprocess_data(df):
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    train_df, val_df, test_df = split_data(df)
    train_df.to_csv("../data/train_dataset.csv", index=False)
    val_df.to_csv("../data/val_dataset.csv", index=False)
    test_df.to_csv("../data/test_dataset.csv", index=False)

    return train_df, val_df, test_df


