import numpy as np
from loguru import logger


def split_data_by_date_block(df, date_split):
    """
    Attempts to split the dataframe into training and testing sets based on date block numbers.
    It starts from the highest date block number and tries to find a valid split where both
    training and testing sets have more than zero rows.

    Args:
        df (DataFrame): The dataframe to split.

    Returns:
        tuple: A tuple containing two dataframes, (df1, df2) for training and testing respectively.

    Raises:
        ValueError: If a valid split cannot be found.
    """
    df1 = df[df["d"] <= date_split]
    df2 = df[df["d"] > date_split]
    if len(df2) > 0 and len(df1) > 0:
        return df1, df2
    raise ValueError("Unable to find a valid split for the data.")


def reduce_mem_usage(df, float16_flag=True, verbose=True):
    numerics = ["int16", "int32", "int64", "float16", "float32", "float64"]
    start_mem = df.memory_usage().sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == "int":
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if float16_flag and c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        reduction = 100 * (start_mem - end_mem) / start_mem
        logger.info("Memory usage decreased to {:.2f} MB ({:.1f}% reduction)", end_mem, reduction)
    return df
