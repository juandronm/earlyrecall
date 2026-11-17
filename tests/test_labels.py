import pytest

from earlyrecall.enrich.labels import component_label


@pytest.mark.parametrize(
    ("component", "label"),
    [
        ("SERVICE BRAKES, HYDRAULIC:ANTILOCK/TRACTION CONTROL", "SERVICE BRAKES"),  # comma kept
        ("SERVICE BRAKES", "SERVICE BRAKES"),  # new name maps to itself
        ("ENGINE AND ENGINE COOLING:ENGINE:GASOLINE", "ENGINE"),
        ("FUEL SYSTEM, GASOLINE:DELIVERY", "FUEL/PROPULSION SYSTEM"),
        ("SERVICE BRAKES, AIR", "SERVICE BRAKES, AIR"),  # truck air brakes stay separate
        ("TIRES", "TIRES"),
        ("Chest Clip, Buckle, Harness", "CHILD SEAT"),
        (" AIR BAGS :FRONTAL", "AIR BAGS"),
        ("UNKNOWN OR OTHER", None),
        ("", None),
        (None, None),
    ],
)
def test_component_label(component: str | None, label: str | None) -> None:
    assert component_label(component) == label
