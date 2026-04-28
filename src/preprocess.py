import pandas as pd


def load_dataset(path):

    df=pd.read_csv(path)

    print('\nColumns found:')
    print(df.columns)

    return df


def build_feature_text(df):

    df['profile']= (
        df['Skills'].fillna('') + ' ' +
        df['Education'].fillna('') + ' ' +
        df['YearsExperience'].astype(str)+
        ' years experience'
    )

    return df


def preprocess_data(path):

    df=load_dataset(path)

    df=build_feature_text(df)

    X=df['profile']
    y=df['JobRole']

    return X,y