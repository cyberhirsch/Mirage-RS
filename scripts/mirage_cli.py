"""Registers the Mirage add-on from this checkout, for command-line rendering
without installing it:

    blender -b scene.blend -P scripts/mirage_cli.py -E MIRAGE -o //render_#### -F OPEN_EXR -f 1
    blender -b scene.blend -P scripts/mirage_cli.py -E MIRAGE -s 1 -e 250 -a

Blender handles its arguments in order, so -P must come before -E, -f and -a.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "addon"))
import mirage  # noqa: E402

mirage.register()
