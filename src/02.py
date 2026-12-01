import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os

ROOT = Path('/Users/canderson/Documents/school/BIOS6011/assignments/final')
INFILE = ROOT / "out" / 'daily_health.parquet'

d = pd.read_parquet(INFILE)
d.shape
