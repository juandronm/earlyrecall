"""Component labels taken from NHTSA's `component` field.

Each complaint row holds one component path such as `SERVICE BRAKES, HYDRAULIC:ANTILOCK`, and
a complaint with several components has one row per component under the same ODINO. The label
is the part before the first `:`. Commas belong to the names, so never split on them.

NHTSA renamed its top-level components around 2023 (ENGINE AND ENGINE COOLING -> ENGINE, ...).
CANONICAL folds the old names into the new ones, so a time-based split and recall matching see
one name per system.
"""

CANONICAL = {
    "ENGINE AND ENGINE COOLING": "ENGINE",
    "SERVICE BRAKES, HYDRAULIC": "SERVICE BRAKES",
    "SERVICE BRAKES, ELECTRIC": "SERVICE BRAKES",
    "SERVICE BRAKES, HYDRAULIC; AUTOHOLD BRAKE SYSTEM/BRAKE HOLD": "SERVICE BRAKES",
    "FUEL SYSTEM, GASOLINE": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM, DIESEL": "FUEL/PROPULSION SYSTEM",
    "FUEL SYSTEM, OTHER": "FUEL/PROPULSION SYSTEM",
    "HYBRID PROPULSION SYSTEM": "FUEL/PROPULSION SYSTEM",
    "VISIBILITY": "VISIBILITY/WIPER",
    "ELECTRONIC STABILITY CONTROL": "ELECTRONIC STABILITY CONTROL (ESC)",
    # the newer child-seat complaint form writes its own sub-labels into the field
    "Chest Clip, Buckle, Harness": "CHILD SEAT",
    "Carry Handle, Shell, Base": "CHILD SEAT",
    "Insert, Padding": "CHILD SEAT",
    "Tether, Lower Anchor (on car seat or vehicle)": "CHILD SEAT",
    "I suspect the car seat is counterfeit": "CHILD SEAT",
}

# No usable label: the row is dropped from training and eval.
UNLABELED = frozenset({"", "UNKNOWN OR OTHER", "Other/I am not sure", "NONE"})


def component_label(component: str | None) -> str | None:
    """Canonical top-level label for one NHTSA component path, or None when it has none."""
    top = (component or "").split(":", 1)[0].strip()
    return None if top in UNLABELED else CANONICAL.get(top, top)
