from typing import Optional
import pandas as pd
from jobguard.config import FAKE_JOB_CSV

def load_fake_job_postings(csv_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load the fake job postings dataset into a pandas DataFrame.

    Parameters
    ----------
    csv_path : Optional[str]
        Optional path to the CSV file. If not provided, the default
        path from config.FAKE_JOB_CSV will be used.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the dataset.

    Raises
    ------
    FileNotFoundError
        If the CSV file cannot be found at the specified location.
    :param csv_path:
    :return:
    """
    # Decide which path to use: user-provided or default from config
    if csv_path is None:
        path_to_use = FAKE_JOB_CSV
    else:
        path_to_use = csv_path

    # Read the CSV into a pandas DataFrame
    try:
        df = pd.read_csv(path_to_use)
    except FileNotFoundError as e:
        # Raise a clearer error message for the user
        raise FileNotFoundError(f"CSV file not found at: {path_to_use}") from e

    return df
