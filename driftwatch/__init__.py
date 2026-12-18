"""DriftWatch AI -- dataset & prediction drift monitor (pure stdlib)."""
from .data import Dataset, infer_column_type, load_csv
from .monitor import DriftReport, Thresholds, compare_datasets

__version__ = "1.0.0"
__all__ = ["Dataset", "DriftReport", "Thresholds", "compare_datasets",
           "infer_column_type", "load_csv", "__version__"]
