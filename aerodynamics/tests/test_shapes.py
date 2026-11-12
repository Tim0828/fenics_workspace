import numpy as np
import pytest

from aerodynamics import shapes
from aerodynamics.shapes import DesignBox, Shape, ShapeRules, check_shape


def circle(center=(0.3, 0.2), radius=0.05):
    return shapes.superellipse(center, radius, radius, 2.0)


def test_circle_area_perimeter_and_signed_distance():
    shape = circle()
    assert shape.area == pytest.approx(np.pi * 0.05 ** 2, rel=1e-4)
    assert shape.perimeter == pytest.approx(2 * np.pi * 0.05, rel=1e-4)
    points = np.array([[0.3, 0.2], [0.3, 0.27], [0.5, 0.2], [0.33, 0.2]])
    exact = np.hypot(points[:, 0] - 0.3, points[:, 1] - 0.2) - 0.05
    assert np.allclose(shapes.signed_distance(shape, points), exact, atol=1e-5)


def test_curves_are_counter_clockwise_and_corners_follow():
    clockwise = Shape([circle().curves[0][::-1]], "test", {})
    assert shapes.polygon_area(clockwise.curves[0]) > 0
    airfoil = shapes.naca((0.3, 0.2), 0.2, 0.02, 0.4, 0.12, 0.1)
    (corner,) = airfoil.corners[0]
    # The corner is the trailing edge: the most downstream point at AoA 0.1.
    trailing = airfoil.curves[0][corner]
    assert trailing[0] == pytest.approx(airfoil.curves[0][:, 0].max(), abs=1e-3)
    assert shapes.polygon_area(airfoil.curves[0]) > 0


def test_smooth_shapes_have_no_corners():
    assert all(len(c) == 0 for c in circle().corners)
    assert all(len(c) == 0 for c in shapes.fourier(
        (0.3, 0.2), 0.05, [0.05, 0.02], [0.0, 0.01]).corners)


def test_union_of_overlapping_and_separate_bodies():
    a, b = circle((0.25, 0.2)), circle((0.31, 0.2))
    merged = shapes.union([a, b])
    assert len(merged.curves) == 1
    # Area of two overlapping discs: 2 pi r^2 - lens.
    r, d = 0.05, 0.06
    lens = 2 * r ** 2 * np.arccos(d / (2 * r)) - d / 2 * np.sqrt(4 * r ** 2 - d ** 2)
    assert merged.area == pytest.approx(2 * np.pi * r ** 2 - lens, rel=5e-3)
    # The two concave junctions are corners.
    assert len(merged.corners[0]) == 2
    separate = shapes.union([circle((0.2, 0.2), 0.03), circle((0.4, 0.2), 0.03)])
    assert len(separate.curves) == 2


def test_check_shape_detects_violations():
    box, rules = DesignBox(), ShapeRules()
    assert check_shape(circle(), box, rules) == []
    assert "outside the design box" in check_shape(circle((0.12, 0.2)), box, rules)
    assert any("area" in i for i in check_shape(circle(radius=0.02), box, rules))
    thin = shapes.superellipse((0.3, 0.2), 0.08, 0.004, 2.0)
    assert any("thinner" in i or "radius" in i for i in check_shape(thin, box, rules))
    close = shapes.union([circle((0.25, 0.2), 0.04), circle((0.34, 0.2), 0.04)])
    assert any("gap" in i for i in check_shape(close, box, rules))


def test_round_trip_dict():
    shape = shapes.naca((0.3, 0.2), 0.2, 0.02, 0.4, 0.12, 0.1)
    copy = Shape.from_dict(shape.to_dict())
    assert np.allclose(copy.curves[0], shape.curves[0])
    assert np.array_equal(copy.corners[0], shape.corners[0])


@pytest.mark.parametrize("family", list(shapes.FAMILIES))
def test_random_shapes_are_valid(family):
    rng = np.random.default_rng(3)
    shape = shapes.random_shape(rng, family=family)
    assert shape.family == family
    assert check_shape(shape) == []


@pytest.mark.parametrize("family", ["naca", "union"])
def test_signed_distance_matches_brute_force(family):
    rng = np.random.default_rng(8)
    shape = shapes.random_shape(rng, family=family)
    lower, upper = shape.bounding_box
    points = rng.uniform(lower - 0.05, upper + 0.05, size=(5000, 2))
    a = np.vstack(shape.curves)
    b = np.vstack([np.roll(c, -1, axis=0) for c in shape.curves])
    brute = shapes._segment_distance(points, a, b)
    fast = shapes.signed_distance(shape, points)
    assert np.allclose(np.abs(fast), brute, atol=1e-12)
    assert np.array_equal(fast < 0, shapes.inside(shape, points))


def test_union_ignores_part_corners_buried_inside_another_part():
    # The trailing edge at (0.36, 0.2) lies inside the superellipse; it must
    # not be snapped onto the union boundary (e.g. onto the leading edge).
    airfoil = shapes.naca((0.3, 0.2), 0.12, 0.0, 0.4, 0.12, 0.0)
    merged = shapes.union([airfoil, shapes.superellipse((0.33, 0.2), 0.07, 0.05)])
    corners = merged.curves[0][merged.corners[0]]
    assert len(corners) == 2  # the two concave junctions only
    assert np.allclose(corners[:, 0], 0.26, atol=2e-3)


def test_union_junction_neck_is_checked_for_thickness():
    # Two ellipses that barely overlap form a ~3 mm neck between the two
    # junction corners: thinner than min_feature, so the shape is invalid.
    neck = shapes.union([shapes.superellipse((0.3, 0.2), 0.05, 0.03),
                         shapes.superellipse((0.3999, 0.2), 0.05, 0.03)])
    assert len(neck.curves) == 1
    assert "feature thinner than min_feature" in check_shape(neck)


@pytest.mark.parametrize("chord, thickness",
                         [(0.12, 0.08), (0.2, 0.08), (0.25, 0.05), (0.2, 0.02)])
def test_union_keeps_the_exposed_trailing_edge_of_a_thin_airfoil(chord, thickness):
    # The contour cuts a thin trailing edge back (3-5 mm at t = 0.08, ~2 cm at
    # t = 0.02); it is still a corner of the union because it does not lie
    # inside the other part, and it lands on the contour vertex at the tip.
    airfoil = shapes.naca((0.3, 0.2), chord, 0.0, 0.4, thickness, 0.26)
    trailing_edge = airfoil.curves[0][airfoil.corners[0][0]]
    leading_edge = airfoil.curves[0][np.argmax(np.linalg.norm(
        airfoil.curves[0] - trailing_edge, axis=1))]
    merged = shapes.union([airfoil, shapes.superellipse(leading_edge, 0.02, 0.02)])
    (curve,), (corners,) = merged.curves, merged.corners
    tip = int(np.argmin(np.linalg.norm(curve - trailing_edge, axis=1)))
    assert tip in corners
