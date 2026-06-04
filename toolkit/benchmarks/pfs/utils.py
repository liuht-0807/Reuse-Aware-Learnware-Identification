def filter_data_by_date_block(df, dataset_name):
    """
    Filters the dataframe to include only valid date blocks.
    Specific rules are applied based on the dataset name.

    Args:
        df (DataFrame): The original dataframe to filter.
        dataset_name (str): The name of the dataset to apply specific rules.

    Returns:
        DataFrame: The filtered dataframe.
    """
    if dataset_name == "luke":
        df = df[~df.date_block_num.isin([0, 1, 33, 34])]
    else:
        df = df[df.date_block_num <= 33]
    return df


def split_data_by_date_block(df):
    """
    Attempts to split the dataframe into training and testing sets based on date block numbers.
    It starts from the highest date block number and tries to find a valid split where both
    training and testing sets have more than zero rows.
    """

    # remove data of data_block_num=34, i.e., 2015.11
    # this is test set in competition
    date_block_split = 30

    for date_split in range(date_block_split, -1, -1):
        df1 = df[df["date_block_num"] <= date_split]
        df2 = df[df["date_block_num"] > date_split]
        if len(df2) > 0 and len(df1) > 0:
            return df1, df2
    raise ValueError("Unable to find a valid split for the data.")
