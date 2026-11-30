"""Part 3: ML and AI for the I-94 traffic corridor."""
import logging
import warnings

# Import-time deprecation noise from matplotlib/pyparsing would otherwise bury our own log lines
logging.getLogger("matplotlib").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*deprecated - use.*")
warnings.filterwarnings("ignore", module=r"matplotlib.*")
warnings.filterwarnings("ignore", module=r"pyparsing.*")
warnings.filterwarnings("ignore", message="The NumPy global RNG was seeded.*", category=FutureWarning)
try:  # pyparsing installs its own "default" filter on import, so ours must be added afterwards
    from pyparsing import PyparsingDeprecationWarning
    warnings.filterwarnings("ignore", category=PyparsingDeprecationWarning)
except ImportError:
    pass
