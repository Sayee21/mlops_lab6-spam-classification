import os
import pandas as pd


def load_spam_dataset(data_folder="data"):
    file_names = [
        "Youtube01-Psy.csv",
        "Youtube02-KatyPerry.csv",
        "Youtube03-LMFAO.csv",
        "Youtube04-Eminem.csv",
        "Youtube05-Shakira.csv",
    ]

    dfs = []
    for i, file_name in enumerate(file_names, start=1):
        file_path = os.path.join(data_folder, file_name)
        df = pd.read_csv(file_path)
        df["video"] = i
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)

    df_all = df_all.rename(columns={
        "CONTENT": "text",
        "CLASS": "label",
        "AUTHOR": "author",
        "DATE": "date"
    })

    df_all = df_all[["author", "date", "text", "label", "video"]]

    df_train = df_all[df_all["video"] != 5].reset_index(drop=True)
    df_test = df_all[df_all["video"] == 5].reset_index(drop=True)

    return df_train, df_test


def display_dataset_shape(df_train, df_test):
    print("Train shape:", df_train.shape)
    print("Test shape:", df_test.shape)


def sample_comments(df, n=10, random_state=42):
    return df[["author", "text", "label", "video"]].sample(n, random_state=random_state)
