"""Home feed algorithms for TypeType."""

import os

# The release image names its own version, the one every TypeType service shares.
__version__ = os.environ.get("RECOMMENDER_VERSION", "").strip() or "1.23.0"
