import pytensor.tensor as pt

from pytensor.tensor import TensorVariable


def normalize_rows(jacobian: TensorVariable) -> TensorVariable:
    """Divide each row by its largest absolute entry, leaving an all-zero row at zero."""
    scale = pt.max(pt.abs(jacobian), axis=1, keepdims=True)
    return jacobian / pt.switch(pt.eq(scale, 0), 1, scale)


def singular_value_decomposition(
    jacobian: TensorVariable, tol: float
) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
    """
    Return the singular values, the right singular vectors and the rank of ``jacobian``.

    There is one singular value per parameter, in decreasing order, padded with zeros when there are fewer moments
    than parameters. Row ``k`` of the right singular vectors pairs with singular value ``k``, so the rows from
    ``rank`` onwards span the null space. The rank counts singular values above ``tol`` times the largest one.
    """
    _, singular_values, right_singular_vectors = pt.linalg.svd(jacobian, full_matrices=True)
    n_missing = jacobian.shape[1] - singular_values.shape[0]
    singular_values = pt.concatenate([singular_values, pt.zeros(n_missing)])
    rank = pt.sum(singular_values > tol * singular_values[0])
    return singular_values, right_singular_vectors, rank


def pairwise_cosines(jacobian: TensorVariable) -> TensorVariable:
    """Cosine of the angle between every pair of columns, NaN where a column is zero."""
    norms = pt.sqrt(pt.sum(jacobian**2, axis=0))
    return (jacobian.T @ jacobian) / pt.outer(norms, norms)


def multiple_collinearity(jacobian: TensorVariable, tol: float) -> TensorVariable:
    """
    Cosine between each column and its projection onto the span of the other columns, NaN where a column is zero.

    The span keeps the left singular vectors of the other columns whose singular values exceed ``tol`` times the
    largest, so the projection is taken at the same tolerance as the rank.
    """
    n_parameters = jacobian.shape[1]
    others = jacobian[None] * (1 - pt.eye(n_parameters))[:, None, :]
    left_singular_vectors, singular_values, _ = pt.linalg.svd(others, full_matrices=False)
    kept = singular_values > tol * singular_values[:, 0, None]
    basis = left_singular_vectors * kept[:, None, :]

    columns = jacobian.T
    coefficients = pt.sum(basis * columns[:, :, None], axis=1)
    projections = pt.sum(basis * coefficients[:, None, :], axis=2)
    return pt.sqrt(pt.sum(projections**2, axis=1) / pt.sum(columns**2, axis=1))
