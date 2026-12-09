from collections.abc import Mapping, Sequence

import pymc as pm
import pytensor.tensor as pt

from pytensor.tensor.random.basic import NormalRV
from pytensor.tensor.variable import TensorVariable

from gEconpy.parser.ast import GCNDistribution


def shock_distribution(declaration: GCNDistribution, parameters: Mapping[str, TensorVariable]) -> TensorVariable:
    """
    Build the PyMC distribution a shock declaration describes, as a graph over the model's parameter tensors.

    Parameters
    ----------
    declaration : GCNDistribution
        The shock's distribution declaration.
    parameters : mapping of str to TensorVariable
        Tensor of each parameter, keyed by parameter name. An argument naming a parameter becomes its tensor, and
        any other argument is a constant.

    Returns
    -------
    distribution : TensorVariable
        The output of ``pm.<family>.dist``, whose inputs are the argument graphs.
    """
    arguments = {
        name: _distribution_argument(value, declaration.parameter_name, parameters)
        for name, value in declaration.dist_kwargs.items()
        if value is not None
    }
    return getattr(pm, declaration.dist_name).dist(**arguments)


def _distribution_argument(
    value: float | str, shock_name: str, parameters: Mapping[str, TensorVariable]
) -> float | TensorVariable:
    if not isinstance(value, str):
        return float(value)
    if value in parameters:
        return parameters[value]
    try:
        return float(value)
    except ValueError:
        raise ValueError(
            f"The distribution of shock '{shock_name}' names '{value}', which is not among the given parameters."
        ) from None


def shock_variance(distribution: TensorVariable) -> TensorVariable:
    """
    Return the variance of a scalar shock distribution as a graph over its inputs.

    Parameters
    ----------
    distribution : TensorVariable
        A shock distribution built by :func:`shock_distribution`.

    Returns
    -------
    variance : TensorVariable
        The variance of the distribution.
    """
    node = distribution.owner
    if not isinstance(node.op, NormalRV):
        raise NotImplementedError(
            f"The variance of a {type(node.op).__name__.removesuffix('RV')} shock is not available. Only Normal "
            "shocks are supported."
        )
    _mu, sigma = node.op.dist_params(node)
    return sigma**2


def shock_covariance(
    shock_names: Sequence[str],
    declarations: Mapping[str, GCNDistribution],
    parameters: Mapping[str, TensorVariable],
) -> TensorVariable:
    """
    Build the covariance matrix of the declared shocks as a graph over the model's parameter tensors.

    Parameters
    ----------
    shock_names : sequence of str
        Shock names, in the order of the matrix rows.
    declarations : mapping of str to GCNDistribution
        Distribution declaration of each shock, keyed by shock name.
    parameters : mapping of str to TensorVariable
        Tensor of each parameter, keyed by parameter name.

    Returns
    -------
    covariance : TensorVariable
        The diagonal covariance matrix of the shocks.
    """
    undeclared = [name for name in shock_names if name not in declarations]
    if undeclared:
        raise ValueError(
            f"These shocks have no declared distribution, so their covariance is unknown: {', '.join(undeclared)}"
        )

    if not shock_names:
        return pt.zeros((0, 0))

    variances = [shock_variance(shock_distribution(declarations[name], parameters)) for name in shock_names]
    return pt.diag(pt.stack(variances))
