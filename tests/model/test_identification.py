import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from numpy.testing import assert_allclose

from gEconpy.model.identification import (
    multiple_collinearity,
    normalize_rows,
    pairwise_cosines,
    singular_value_decomposition,
)

TOL = 1e-8


@pytest.fixture(scope="module")
def diagnostics():
    jacobian = pt.matrix("jacobian")
    singular_values, right_singular_vectors, rank = singular_value_decomposition(jacobian, tol=TOL)
    return pytensor.function(
        [jacobian],
        [
            singular_values,
            right_singular_vectors,
            rank,
            pairwise_cosines(jacobian),
            multiple_collinearity(jacobian, tol=TOL),
        ],
    )


def test_dependent_column_gives_its_null_direction(diagnostics):
    base = np.random.default_rng(0).normal(size=(6, 2))
    jacobian = np.column_stack([base, base[:, 0] + 2 * base[:, 1]])

    singular_values, right_singular_vectors, rank, _, collinearity = diagnostics(jacobian)

    assert rank == 2
    assert singular_values[2] < TOL * singular_values[0]
    null_direction = right_singular_vectors[rank]
    expected = np.array([1, 2, -1]) / np.sqrt(6)
    assert_allclose(np.sign(null_direction @ expected) * null_direction, expected, atol=1e-12)
    assert_allclose(collinearity, 1.0, atol=1e-12)


def test_zero_column_drops_rank_and_has_undefined_cosines(diagnostics):
    jacobian = np.column_stack([np.random.default_rng(4).normal(size=(5, 2)), np.zeros(5)])

    _, right_singular_vectors, rank, cosines, collinearity = diagnostics(jacobian)

    assert rank == 2
    assert_allclose(np.abs(right_singular_vectors[rank]), [0.0, 0.0, 1.0], atol=1e-12)
    assert np.isnan(cosines[2]).all()
    assert np.isnan(cosines[:, 2]).all()
    assert np.isnan(collinearity[2])
    assert np.isfinite(collinearity[:2]).all()


def test_fewer_moments_than_parameters_pads_singular_values(diagnostics):
    jacobian = np.random.default_rng(1).normal(size=(2, 4))

    singular_values, right_singular_vectors, rank, _, _ = diagnostics(jacobian)

    assert rank == 2
    assert singular_values.shape == (4,)
    assert_allclose(singular_values[2:], 0.0)
    assert_allclose(jacobian @ right_singular_vectors[rank:].T, 0.0, atol=1e-12)


def test_orthogonal_columns_are_full_rank_and_uncorrelated(diagnostics):
    jacobian = np.linalg.qr(np.random.default_rng(2).normal(size=(5, 3)))[0] * [1.0, 10.0, 0.1]

    _, _, rank, cosines, collinearity = diagnostics(jacobian)

    assert rank == 3
    assert_allclose(cosines, np.eye(3), atol=1e-12)
    assert_allclose(collinearity, 0.0, atol=1e-12)


def test_cosines_match_least_squares_projection(diagnostics):
    jacobian = np.random.default_rng(3).normal(size=(8, 4))

    _, _, _, cosines, collinearity = diagnostics(jacobian)

    norms = np.linalg.norm(jacobian, axis=0)
    assert_allclose(cosines, jacobian.T @ jacobian / np.outer(norms, norms))
    for column in range(4):
        others = np.delete(jacobian, column, axis=1)
        coefficients = np.linalg.lstsq(others, jacobian[:, column])[0]
        assert_allclose(collinearity[column], np.linalg.norm(others @ coefficients) / norms[column])


def test_normalize_rows_scales_by_row_maximum_and_keeps_zero_rows():
    jacobian = pt.matrix("jacobian")
    values = np.array([[2.0, -4.0], [0.0, 0.0], [0.5, 0.25]])

    normalized = normalize_rows(jacobian).eval({jacobian: values})

    assert_allclose(normalized, [[0.5, -1.0], [0.0, 0.0], [1.0, 0.5]])
