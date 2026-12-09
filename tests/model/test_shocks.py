import numpy as np
import pytensor.tensor as pt
import pytest

from gEconpy.model.shocks import shock_covariance, shock_distribution, shock_variance
from gEconpy.parser.ast import GCNDistribution


def test_shock_covariance_follows_the_parameter_tensors():
    sigma_a, precision = pt.scalar("sigma_a"), pt.scalar("precision")
    declarations = {
        "epsilon_a": GCNDistribution(
            parameter_name="epsilon_a", dist_name="Normal", dist_kwargs={"mu": 0, "sigma": "sigma_a"}
        ),
        "epsilon_b": GCNDistribution(
            parameter_name="epsilon_b", dist_name="Normal", dist_kwargs={"mu": 0, "tau": "precision"}
        ),
        "epsilon_c": GCNDistribution(
            parameter_name="epsilon_c", dist_name="Normal", dist_kwargs={"mu": 0, "sigma": 0.3}
        ),
    }

    covariance = shock_covariance(
        shock_names=["epsilon_c", "epsilon_a", "epsilon_b"],
        declarations=declarations,
        parameters={"sigma_a": sigma_a, "precision": precision},
    )

    np.testing.assert_allclose(covariance.eval({sigma_a: 0.1, precision: 4.0}), np.diag([0.09, 0.01, 0.25]))


def test_a_model_without_shocks_has_an_empty_covariance():
    assert shock_covariance(shock_names=[], declarations={}, parameters={}).eval().shape == (0, 0)


def test_a_shock_without_a_declaration_has_no_covariance():
    declaration = GCNDistribution(parameter_name="epsilon_a", dist_name="Normal", dist_kwargs={"mu": 0, "sigma": 0.1})

    with pytest.raises(ValueError, match="no declared distribution, so their covariance is unknown: epsilon_b"):
        shock_covariance(shock_names=["epsilon_a", "epsilon_b"], declarations={"epsilon_a": declaration}, parameters={})


def test_a_non_normal_shock_has_no_variance_yet():
    declaration = GCNDistribution(
        parameter_name="epsilon_a", dist_name="StudentT", dist_kwargs={"nu": 5.0, "mu": 0, "sigma": 0.1}
    )

    with pytest.raises(NotImplementedError, match="The variance of a StudentT shock is not available"):
        shock_variance(shock_distribution(declaration, parameters={}))


def test_a_shock_naming_a_parameter_without_a_tensor_raises():
    declaration = GCNDistribution(
        parameter_name="epsilon_a", dist_name="Normal", dist_kwargs={"mu": 0, "sigma": "sigma_a"}
    )

    with pytest.raises(ValueError, match="shock 'epsilon_a' names 'sigma_a', which is not among the given parameters"):
        shock_distribution(declaration, parameters={})
