# Lets tests in every paper folder do `from core.trainer import fit`.
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
