import sys
import platform
from importlib.metadata import version

print("Python:", sys.version.split()[0])
print("Operating System:", platform.platform())

for library in [
    "yfinance",
    "pandas",
    "numpy",
    "scikit-learn",
    "matplotlib"
]:
    print(f"{library}: {version(library)}")
