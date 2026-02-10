import pandas as pd
from typing import List


def combine_text_columns(
    df: pd.DataFrame,
    text_cols: List[str],
    output_col: str = "combined_text",
) -> pd.DataFrame:
    """
    Combine multiple text columns into a single text column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    text_cols : List[str]
        List of text column names to combine.
    output_col : str
        Name of the resulting combined text column.

    Returns
    -------
    pd.DataFrame
        DataFrame with an added `output_col`.
    """
    df = df.copy()

    def _combine_row(row):
        parts = []
        for col in text_cols:
            value = row.get(col, "")
            if pd.isna(value):
                value = ""
            parts.append(str(value))
        return " \n ".join(parts)

    df[output_col] = df.apply(_combine_row, axis=1)
    return df
