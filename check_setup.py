import sys
from importlib import import_module

print("Python version:", sys.version.split()[0])
print("Python location:", sys.executable)
print()

libraries = [
    "numpy", "pandas", "matplotlib", "seaborn",
    "sklearn", "joblib", "streamlit", "ipykernel",
]

for name in libraries:
    try:
        module = import_module(name)
        print(f"OK      {name} {module.__version__}")
    except ImportError as error:
        print(f"FAILED  {name}: {error}")