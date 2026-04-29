import urllib.request
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR, TRAIN_FILE, TEST_FILE, TRAIN_URL, TEST_URL


COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty"
]


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        print(f"File already exists: {output_path}")
        return

    print(f"Downloading: {url}")
    urllib.request.urlretrieve(url, output_path)
    print(f"Saved to: {output_path}")


def load_nsl_kdd() -> tuple[pd.DataFrame, pd.DataFrame]:
    download_file(TRAIN_URL, TRAIN_FILE)
    download_file(TEST_URL, TEST_FILE)

    train_df = pd.read_csv(TRAIN_FILE, names=COLUMNS)
    test_df = pd.read_csv(TEST_FILE, names=COLUMNS)

    return train_df, test_df


if __name__ == "__main__":
    train, test = load_nsl_kdd()
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print(train.head())