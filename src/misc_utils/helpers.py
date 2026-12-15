# Various helper functions and constants
from typing import List
import os
import numpy as np

# For plotting:
COLORS = [
    'red', 
    'green', 
    'blue', 
    'yellow', 
    'cyan', 
    'magenta', 
    'orange', 
    'purple', 
    'brown', 
    'pink', 
    'gray', 
    'olive'
]


def extract_data_files(data_dir: str, file_type: str) -> List[str]:
    """
    Find files of the specified data type and aggregate their full paths.
    """
    filepaths: List[str] = []

    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith(file_type):
                path = os.path.join(root, file)
                if (not os.path.basename(path).startswith('.')) and (os.path.getsize(path) != 0):  # no hidden files and empty files
                    filepaths.append(path)

    return filepaths


def load_class_dict(class_path):
    assert os.path.exists(class_path), f"Could not find path to classification dictionary file: {class_path}"
    class_dict = np.load(class_path, allow_pickle=True)
    class_dict = class_dict.item()
    return class_dict


def write_to_log(log, message):
    log.write(message)
    log.flush()
