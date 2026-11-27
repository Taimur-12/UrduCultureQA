import pandas as pd

def load_annotations(path1, path2, name1, name2):
    df1 = pd.read_csv(path1)
    df2 = pd.read_csv(path2)

    df1.columns = df1.columns.str.strip()
    df2.columns = df2.columns.str.strip()

    df1 = df1.rename(columns={
        "requires_pakistani_adaptation": f"{name1}_pakistani_adaptation"
    })

    df2 = df2.rename(columns={
        "requires_pakistani_adaptation": f"{name2}_pakistani_adaptation"
    })

    return df1, df2

def merge_annotators(df1, df2, name1, name2):
    col1 = f"{name1}_pakistani_adaptation"
    col2 = f"{name2}_pakistani_adaptation"
    
    df_base = df1[[
        'datapoint_uid', 'source', 'culture_key', 'number_id',
        'original_question_English', 'original_question_answer',
        'counterfactual_question_English', 'counterfactual_question_answer',
        'confounding_question_English', 'confounding_question_answer',
        col1
    ]]

    df_aligned = pd.merge(
        df_base,
        df2[['datapoint_uid', col2]],
        on='datapoint_uid',
        how='inner'
    )

    return df_aligned.drop_duplicates(subset='original_question_English')