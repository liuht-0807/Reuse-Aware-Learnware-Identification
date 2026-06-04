import math
import os

N_FEATURE_SPLITS = 5
N_LEARNWARE_SPLIT = 3
N_USER_SPLIT = 2

LEARNWARE_NUM = math.comb(N_FEATURE_SPLITS, N_LEARNWARE_SPLIT)

ROOT_PATH = os.path.abspath(os.path.join(__file__, ".."))
DATASET_PATH = os.path.join(ROOT_PATH, "datasets")
METADATA_PATH = os.path.join(ROOT_PATH, "datasets_metadata")
