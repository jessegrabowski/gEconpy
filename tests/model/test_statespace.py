import re
import warnings

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
import xarray as xr

from numpy.testing import assert_allclose
from pymc_extras.statespace.core.statespace import PyMCStateSpace
from pymc_extras.statespace.utils.constants import ALL_STATE_DIM
from pytensor.graph.traversal import ancestors
from pytensor.tensor.variable import TensorConstant
from scipy import stats

from gEconpy import solve_perfect_foresight, statespace_from_gcn
from gEconpy.model.pruning import (
    compile_pruned_second_order_moments,
    compile_pruned_second_order_path,
    compile_pruned_second_order_system,
    pruned_second_order_path,
)
from gEconpy.model.statespace import (
    DSGEStateSpace,
    _steady_state_intercept,
    data_from_prior,
    prepare_mixed_frequency_data,
)
from gEconpy.model.statistics import autocorrelation_matrix
from tests._resources.cache_compiled_models import (
    load_and_cache_model,
    load_and_cache_statespace,
)
from tests.conftest import TEST_GCNS


@pytest.fixture(scope="module")
def rbc_statespace():
    return statespace_from_gcn(TEST_GCNS / "rbc_linearized.gcn", verbose=False)


def _evaluate_at(ss_mod, outputs, param_values):
    """Compile ``outputs`` as a function of the statespace input parameters and evaluate it at ``param_values``."""
    inputs = [v for v in ss_mod.input_parameters if v.name in param_values]
    fn = pytensor.function(inputs, outputs, on_unused_input="ignore")
    return fn(*[param_values[v.name] for v in inputs])


def _eval_augmented_matrices(ss_mod):
    param_values = load_and_cache_model("rbc_linearized.gcn").parameters()
    T, R = _evaluate_at(ss_mod, [ss_mod.ssm["transition"], ss_mod.ssm["selection"]], param_values)
    Z = ss_mod._make_design_matrix()
    return T, R, Z


@pytest.mark.parametrize(
    "gcn_file",
    [
        "one_block_1_ss.gcn",
        "open_rbc.gcn",
        pytest.param("full_nk.gcn", marks=pytest.mark.include_nk),
        "rbc_linearized.gcn",
        "sarima2_12.gcn",
        pytest.param(
            "tank_informal_root.gcn",
            marks=pytest.mark.filterwarnings("ignore:Numba will use object mode:UserWarning"),
        ),
    ],
)
def test_statespace_matrices_agree_with_model(gcn_file):
    ss_mod = load_and_cache_statespace(gcn_file)
    model = load_and_cache_model(gcn_file)

    inputs = pm.pytensorf.inputvars(ss_mod.linearized_system)
    input_names = [x.name for x in inputs]
    f = pytensor.function(inputs, ss_mod.linearized_system, on_unused_input="ignore")
    mod_matrices = model.linearize_model(verbose=False, steady_state_kwargs={"verbose": False, "progressbar": False})

    param_dict = model.parameters()
    ss_matrices = f(**{k: param_dict[k] for k in input_names})

    np.testing.assert_array_equal(ss_mod.var_order, model.var_order)

    # ``ss_mod.linearized_system`` keeps the rows in ``model.eq_order`` and the columns of A, B, and C in
    # ``ss_mod.var_order``, whereas ``model.linearize_model`` undoes both permutations before returning.
    inv_eq = np.argsort(model.eq_order)
    inv_var = ss_mod.inv_var_order
    A_ss, B_ss, C_ss, D_ss = ss_matrices
    A_ss = A_ss[inv_eq][:, inv_var]
    B_ss = B_ss[inv_eq][:, inv_var]
    C_ss = C_ss[inv_eq][:, inv_var]
    D_ss = D_ss[inv_eq]
    ss_matrices = [A_ss, B_ss, C_ss, D_ss]

    for mod_matrix, ss_matrix in zip(mod_matrices, ss_matrices, strict=True):
        np.testing.assert_allclose(mod_matrix, ss_matrix, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("solver", ["gensys", "cycle_reduction", "scan_cycle_reduction"])
def test_statespace_policy_matrices_agree_with_model(solver):
    """The static variables of ``one_block_1_ss`` are eliminated before the solve and their rows restored after it."""
    ss_mod = statespace_from_gcn(TEST_GCNS / "one_block_1_ss.gcn", verbose=False)
    assert ss_mod._dr_order.n_static_var > 0

    ss_mod.configure(observed_states=["Y"], solver=solver, verbose=False)
    model = load_and_cache_model("one_block_1_ss.gcn")

    T_ss, R_ss = _evaluate_at(ss_mod, [ss_mod.ssm["transition"], ss_mod.ssm["selection"]], model.parameters())
    T, R = model.solve_model(
        solver="gensys", return_matrices=True, verbose=False, steady_state_kwargs={"progressbar": False}
    )

    np.testing.assert_allclose(T_ss, T, atol=1e-8)
    np.testing.assert_allclose(R_ss, R, atol=1e-8)


def test_logp_gradient_through_static_elimination_matches_finite_differences():
    """PyMC canonicalizes the logp before differentiating it, which must not reach the gradient of the QR basis."""
    ss_mod = statespace_from_gcn(TEST_GCNS / "one_block_1_ss.gcn", verbose=False)
    assert ss_mod._dr_order.n_static_var > 0

    ss_mod.configure(observed_states=["Y"], solver="gensys", verbose=False)
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        rng.normal(scale=0.01, size=(50,)),
        columns=["Y"],
        index=pd.date_range("2000-01-01", periods=50, freq="QS"),
    )

    with pm.Model() as m:
        ss_mod.to_pymc()
        pm.Gamma("sigma_epsilon", alpha=2, beta=100)
        ss_mod.build_statespace_graph(data, add_norm_check=False)

    calibration = load_and_cache_model("one_block_1_ss.gcn").parameters()
    for name, value in calibration.items():
        m.set_initval(m[name], value)
    m.set_initval(m["sigma_epsilon"], 0.01)

    point = m.initial_point()
    logp = m.compile_logp()
    gradient = m.compile_dlogp()(point)

    step = 1e-5
    value_names = [value_var.name for value_var in m.value_vars]
    finite_differences = [
        (logp(point | {name: point[name] + step}) - logp(point | {name: point[name] - step})) / (2 * step)
        for name in value_names
    ]
    np.testing.assert_allclose(gradient, finite_differences, rtol=1e-4)


@pytest.mark.parametrize(
    "gcn_file",
    ["one_block_1_ss.gcn", "open_rbc.gcn", "rbc_linearized.gcn", "sarima2_12.gcn"],
)
def test_to_pymc_creates_rvs_for_priors(gcn_file):
    ss_mod = load_and_cache_statespace(gcn_file)
    # A model declaring no priors satisfies both assertions below without exercising anything.
    assert ss_mod.param_priors or ss_mod.shock_priors, f"{gcn_file} declares no priors"

    with pm.Model() as m:
        ss_mod.to_pymc()
    rv_names = {rv.name for rv in m.free_RVs}

    assert set(ss_mod.param_priors.keys()) <= rv_names

    hyper_prior_names = {
        name for dist in ss_mod.shock_priors.values() for name in dist.param_name_to_hyper_name.values()
    }
    assert hyper_prior_names <= rv_names


@pytest.mark.parametrize(
    "gcn_file, shock_sd_name",
    [("rbc_linearized.gcn", "sigma_A"), ("open_rbc.gcn", "sigma_epsilon_A")],
    ids=["declared_in_gcn", "undeclared"],
)
def test_a_shock_standard_deviation_takes_the_name_the_gcn_file_gives_it(gcn_file, shock_sd_name):
    """``rbc_linearized`` writes ``epsilon_A[] ~ Normal(mu=0, sigma=sigma_A)``, and ``open_rbc`` declares no prior."""
    ss_mod = load_and_cache_statespace(gcn_file)
    ss_mod.configure(observed_states=["Y"], solver="gensys", verbose=False)

    assert [name for name in ss_mod.param_names if name.startswith("sigma_")] == [shock_sd_name]


def test_backward_direct_solver_produces_finite_logp():
    ss_mod = load_and_cache_statespace("sarima2_12.gcn")
    ss_mod.configure(observed_states=["x"], solver="backward_direct", verbose=False)

    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        rng.normal(size=(100,)),
        columns=["x"],
        index=pd.date_range("2000-01-01", periods=100, freq="MS"),
    )

    with pm.Model() as m:
        ss_mod.to_pymc()
        ss_mod.build_statespace_graph(data)
        logp = m.compile_logp()(m.initial_point())
        assert np.isfinite(logp)


@pytest.mark.filterwarnings("ignore:Provided data contains missing values and will be automatically imputed")
def test_norm_check_is_zero_at_solution(rbc_statespace):
    """The residual norms must be computed in one variable ordering, so they vanish at the policy solution."""
    assert not np.array_equal(rbc_statespace.var_order, np.arange(len(rbc_statespace.var_order)))
    rbc_statespace.configure(observed_states=["Y"], solver="gensys", verbose=False)

    with pm.Model() as m:
        rbc_statespace.to_pymc()
        rbc_statespace.build_statespace_graph(np.full((40, 1), np.nan), add_norm_check=True)
        norm_fn = m.compile_fn(
            [m["deterministic_norm"], m["stochastic_norm"]], inputs=m.value_vars, on_unused_input="ignore"
        )
        norms = norm_fn(m.initial_point())

    np.testing.assert_allclose(norms, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"observed_states": ["NotAState"]}, "unknown to the model and cannot be set as observed: NotAState"),
        ({"observed_states": ["Y"], "measurement_error": ["K"]}, "not observed, and cannot have measurement error: K"),
        (
            {"observed_states": ["Y"], "temporal_aggregation": {"K": "sum"}},
            "temporal_aggregation variables are not in observed_states: K",
        ),
        (
            {"observed_states": ["Y"], "temporal_aggregation": {"Y": "median"}},
            "Invalid aggregation methods: Y='median'",
        ),
        (
            {"observed_states": ["Y"], "temporal_aggregation": {"Y": "sum"}, "aggregation_period": 1},
            "aggregation_period must be >= 2",
        ),
        (
            {"observed_states": ["Y"], "ss_obs_intercept": ["K"]},
            "ss_obs_intercept entries are not in observed_states: K",
        ),
        ({"observed_states": ["Y"], "constant_params": ["not_a_param"]}, "cannot be set as constant: not_a_param"),
        ({"observed_states": ["Y"], "solver": "not_a_solver"}, "Unknown solver 'not_a_solver'"),
        (
            {"observed_states": ["Y", "K", "C"]},
            "Stochastic singularity! You requested 3 observed timeseries, but there is only 1 source",
        ),
        ({"observed_states": ["Y", "K", "C"], "measurement_error": ["Y"]}, "there are only 2 sources"),
    ],
    ids=[
        "unknown-observed-state",
        "measurement-error-on-unobserved-state",
        "aggregation-of-unobserved-state",
        "unknown-aggregation-method",
        "aggregation-period-below-two",
        "ss-obs-intercept-on-unobserved-state",
        "unknown-constant-param",
        "unknown-solver",
        "stochastic-singularity-one-source",
        "stochastic-singularity-two-sources",
    ],
)
def test_configure_rejects_inconsistent_arguments(rbc_statespace, kwargs, match):
    with pytest.raises(ValueError, match=match):
        rbc_statespace.configure(verbose=False, **kwargs)


def test_to_pymc_skips_excluded_and_constant_priors(rbc_statespace):
    rbc_statespace.configure(observed_states=["Y"], constant_params=["beta"], solver="gensys", verbose=False)
    assert {"alpha", "beta", "rho_A"} <= set(rbc_statespace.param_priors)

    with pm.Model() as m:
        rbc_statespace.to_pymc(exclude_priors=["alpha"])
    rv_names = {rv.name for rv in m.free_RVs}

    assert "rho_A" in rv_names
    assert "alpha" not in rv_names
    assert "beta" not in rv_names


def test_full_shock_covariance_takes_one_matrix_parameter(rbc_statespace):
    rbc_statespace.configure(observed_states=["Y"], full_shock_covariance=True, solver="gensys", verbose=False)

    assert "state_cov" in rbc_statespace.param_names
    assert "sigma_epsilon_A" not in rbc_statespace.param_names
    assert rbc_statespace.param_dims["state_cov"] == ("shock", "shock_aux")

    Q = rbc_statespace.ssm["state_cov"]
    (state_cov_input,) = pm.pytensorf.inputvars([Q])
    assert state_cov_input.name == "state_cov"
    np.testing.assert_allclose(pytensor.function([state_cov_input], Q)(np.array([[0.04]])), [[0.04]])


@pytest.mark.filterwarnings("ignore:Provided data contains missing values and will be automatically imputed")
def test_data_from_prior_drops_constant_params_and_blanks_requested_fraction(rbc_statespace):
    ss_mod = rbc_statespace
    ss_mod.configure(
        observed_states=["Y", "C", "L"],
        measurement_error=["Y", "C", "L"],
        constant_params=["beta", "delta"],
        solver="scan_cycle_reduction",
        verbose=False,
    )

    with pm.Model(coords=ss_mod.coords) as pm_mod:
        ss_mod.to_pymc()
        for var_name in ss_mod.observed_states:
            pm.Gamma(f"error_sigma_{var_name}", alpha=2, beta=100)

    index = pd.date_range("1990-01-01", periods=40, freq="QS")
    true_params, data, prior_idata = data_from_prior(
        statespace_mod=ss_mod, pymc_model=pm_mod, index=index, n_samples=5, pct_missing=0.1, random_seed=17031
    )

    assert isinstance(true_params, xr.Dataset)
    assert "beta" not in true_params.data_vars
    assert "delta" not in true_params.data_vars
    assert int(true_params["param_idx"]) in range(5)

    assert list(data.columns) == ["Y", "C", "L"]
    assert data.index.equals(index)
    assert (data.isna().sum() == 4).all()
    assert "unconditional_prior" in prior_idata.children


def test_constant_params_auto_excludes_priorless_params(open_rbc_statespace):
    ss_mod = open_rbc_statespace
    ss_mod.configure(observed_states=["Y"], constant_params="auto", solver="scan_cycle_reduction", verbose=False)

    params_with_priors = set(ss_mod.param_priors.keys())
    input_param_names = {x.name for x in ss_mod.input_parameters}
    expected_constant = input_param_names - params_with_priors

    assert expected_constant, "Test requires a model with some prior-less parameters"
    assert set(ss_mod.constant_parameters) == expected_constant
    assert not (expected_constant & set(ss_mod.param_names))
    assert params_with_priors <= set(ss_mod.param_names)


def test_statespace_from_gcn_forwards_filter_settings_and_mode():
    ss_mod = statespace_from_gcn(
        TEST_GCNS / "rbc_linearized.gcn", verbose=False, cov_jitter=1e-6, missing_fill_value=-1.0
    )
    assert ss_mod.cov_jitter == 1e-6
    assert ss_mod.missing_fill_value == -1.0
    assert ss_mod.mode is None

    ss_mod.configure(observed_states=["Y"], solver="gensys", mode="NUMBA", verbose=False)
    assert ss_mod.mode == "NUMBA"
    assert ss_mod.cov_jitter == 1e-6
    assert ss_mod.missing_fill_value == -1.0


def test_temporal_aggregation_sum_accumulates_over_window(rbc_statespace):
    rbc_statespace.configure(
        observed_states=["Y"],
        temporal_aggregation={"Y": "sum"},
        solver="gensys",
        verbose=False,
    )
    T, _R, Z = _eval_augmented_matrices(rbc_statespace)

    k_orig = rbc_statespace._k_model_states
    y_idx = rbc_statespace._orig_state_names.index("Y")

    rng = np.random.default_rng(0)
    x = np.zeros(T.shape[0])
    x[:k_orig] = rng.normal(0, 0.1, size=k_orig)

    quarterly_Y = [x[y_idx]]
    for _ in range(3):
        x = T @ x
        quarterly_Y.append(x[y_idx])

    observation = (Z @ x)[0]
    np.testing.assert_allclose(observation, sum(quarterly_Y), rtol=1e-10)


@pytest.mark.parametrize("aggregation,weight", [("sum", 1.0), ("mean", 0.25)])
def test_temporal_aggregation_design_matrix_weighting(rbc_statespace, aggregation, weight):
    rbc_statespace.configure(
        observed_states=["Y"],
        temporal_aggregation={"Y": aggregation},
        solver="gensys",
        verbose=False,
    )
    Z = rbc_statespace._make_design_matrix()
    np.testing.assert_allclose(Z[0, Z[0] != 0], weight)


def test_aggregated_and_direct_variables_have_correct_design_rows(rbc_statespace):
    rbc_statespace.configure(
        observed_states=["Y", "K"],
        measurement_error=["Y", "K"],
        temporal_aggregation={"Y": "sum"},
        solver="gensys",
        verbose=False,
    )
    _T, _R, Z = _eval_augmented_matrices(rbc_statespace)

    k_orig = rbc_statespace._k_model_states
    y_idx = rbc_statespace._orig_state_names.index("Y")
    k_idx = rbc_statespace._orig_state_names.index("K")

    expected_y_row = np.zeros(rbc_statespace.k_states)
    expected_y_row[y_idx] = 1.0
    expected_y_row[k_orig : k_orig + 3] = 1.0
    np.testing.assert_allclose(Z[0], expected_y_row)

    expected_k_row = np.zeros(rbc_statespace.k_states)
    expected_k_row[k_idx] = 1.0
    np.testing.assert_allclose(Z[1], expected_k_row)


@pytest.mark.filterwarnings("ignore:Provided data contains missing values")
def test_mixed_frequency_data_produces_finite_logp(rbc_statespace):
    rbc_statespace.configure(
        observed_states=["Y", "K"],
        measurement_error=["Y", "K"],
        temporal_aggregation={"Y": "sum"},
        solver="gensys",
        verbose=False,
    )

    rng = np.random.default_rng(0)
    n_quarters = 40
    hf_index = pd.date_range("2000-01-01", periods=n_quarters, freq="QS")

    data = pd.DataFrame(index=hf_index, columns=["Y", "K"])
    data["Y"] = np.nan
    data.loc[data.index[3::4], "Y"] = rng.normal(0, 0.1, size=n_quarters // 4)
    data["K"] = rng.normal(0, 0.1, size=n_quarters)

    with pm.Model():
        rbc_statespace.to_pymc()
        pm.Gamma("error_sigma_Y", alpha=2, beta=100)
        pm.Gamma("error_sigma_K", alpha=2, beta=100)
        rbc_statespace.build_statespace_graph(data, add_norm_check=False)
        logp = pm.modelcontext(None).compile_logp()(pm.modelcontext(None).initial_point())
        assert np.isfinite(logp)


@pytest.mark.parametrize(
    "aggregation_period,expected_shape",
    [(4, (3, 3)), (3, (2, 2)), (2, (1, 1))],
    ids=["quarterly-to-annual", "monthly-to-quarterly", "period-2"],
)
def test_cumulator_shift_matrix_shape_matches_aggregation_period(rbc_statespace, aggregation_period, expected_shape):
    rbc_statespace.configure(
        observed_states=["Y"],
        temporal_aggregation={"Y": "sum"},
        aggregation_period=aggregation_period,
        solver="gensys",
        verbose=False,
    )
    T, _R, _Z = _eval_augmented_matrices(rbc_statespace)
    k_orig = rbc_statespace._k_model_states
    C = T[k_orig:, k_orig:]
    assert C.shape == expected_shape


def test_multiple_aggregated_variables_produce_block_diagonal_structure(rbc_statespace):
    rbc_statespace.configure(
        observed_states=["Y", "C"],
        measurement_error=["Y", "C"],
        temporal_aggregation={"Y": "sum", "C": "sum"},
        aggregation_period=4,
        solver="gensys",
        verbose=False,
    )
    T, _R, _Z = _eval_augmented_matrices(rbc_statespace)

    k_orig = rbc_statespace._k_model_states
    C = T[k_orig:, k_orig:]

    shift = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    expected_C = np.kron(np.eye(2, dtype=np.float32), shift)
    np.testing.assert_allclose(C, expected_C)


@pytest.mark.parametrize(
    "observation_position, expected_rows",
    [("first", [0, 4]), ("last", [3, 7])],
    ids=["first", "last"],
)
def test_prepare_mixed_frequency_data_positions_values_correctly(observation_position, expected_rows):
    annual = pd.DataFrame(
        {"GDP": [100.0, 110.0], "R": [0.05, 0.04]},
        index=pd.to_datetime(["2020-01-01", "2021-01-01"]),
    )

    quarterly = prepare_mixed_frequency_data(annual, high_freq="QS", observation_position=observation_position)

    assert quarterly.shape == (expected_rows[-1] + 1, 2)
    np.testing.assert_array_equal(quarterly.iloc[expected_rows].values, annual.values)
    assert quarterly.drop(quarterly.index[expected_rows]).isna().all().all()


@pytest.mark.parametrize(
    "low_freq_dates, aggregation_period, expected_len, value_position",
    [
        (["2020-01-01"], 12, 12, "2020-12-01"),
        (["2020-01-01", "2020-04-01"], 3, 6, "2020-03-01"),
    ],
    ids=["monthly-to-annual", "monthly-to-quarterly"],
)
def test_prepare_mixed_frequency_data_various_periods(low_freq_dates, aggregation_period, expected_len, value_position):
    low_freq = pd.DataFrame(
        {"GDP": 100.0 + 10.0 * np.arange(len(low_freq_dates))}, index=pd.to_datetime(low_freq_dates)
    )

    result = prepare_mixed_frequency_data(
        low_freq, high_freq="MS", aggregation_period=aggregation_period, observation_position="last"
    )
    assert len(result) == expected_len
    assert result.loc[value_position, "GDP"] == 100.0


def test_mixed_sum_and_mean_aggregation_weights(rbc_statespace):
    rbc_statespace.configure(
        observed_states=["Y", "C"],
        measurement_error=["Y", "C"],
        temporal_aggregation={"Y": "sum", "C": "mean"},
        aggregation_period=4,
        solver="gensys",
        verbose=False,
    )
    _T, _R, Z = _eval_augmented_matrices(rbc_statespace)

    k_orig = rbc_statespace._k_model_states
    y_idx = rbc_statespace._orig_state_names.index("Y")
    c_idx = rbc_statespace._orig_state_names.index("C")

    np.testing.assert_allclose(Z[0, y_idx], 1.0)
    np.testing.assert_allclose(Z[0, k_orig : k_orig + 3], 1.0)

    np.testing.assert_allclose(Z[1, c_idx], 0.25)
    np.testing.assert_allclose(Z[1, k_orig + 3 : k_orig + 6], 0.25)


@pytest.mark.parametrize("method", ["first", "last"])
def test_first_and_last_aggregation_use_direct_selector(rbc_statespace, method):
    rbc_statespace.configure(
        observed_states=["Y"],
        temporal_aggregation={"Y": method},
        solver="gensys",
        verbose=False,
    )

    assert rbc_statespace._n_cumulator_states == 0

    _T, _R, Z = _eval_augmented_matrices(rbc_statespace)
    y_idx = rbc_statespace._orig_state_names.index("Y")

    expected_row = np.zeros(rbc_statespace.k_states)
    expected_row[y_idx] = 1.0
    np.testing.assert_allclose(Z[0], expected_row)


# RBC with a non-trivial analytic steady state (Y_ss is about 3).
NL_GCN = "rbc_2_block_ss.gcn"

# The same RBC plus an Observation block carrying ``Y_obs = log(Y)`` and ``dY_obs = log(Y) - log(Y[-1])`` as model
# identities, the Dynare way of adding observed series. It is the reference for observation-equation equivalence.
OBS_EQ_GCN = "rbc_2_block_obs_eq.gcn"


@pytest.fixture(scope="module")
def open_rbc_statespace():
    return statespace_from_gcn(TEST_GCNS / "open_rbc.gcn", verbose=False)


@pytest.fixture(scope="module")
def rbc_nonlinear_ss():
    return statespace_from_gcn(TEST_GCNS / NL_GCN, verbose=False)


def _eval_obs_pieces(ss_mod, param_values):
    return _evaluate_at(ss_mod, [ss_mod.ssm["obs_intercept"], ss_mod.ssm["design"]], param_values)


def _model_ss_values():
    model = load_and_cache_model(NL_GCN)
    ss_vals = model.steady_state(verbose=False, progressbar=False)
    return model, ss_vals


def test_ss_obs_intercept_evaluates_to_log_v_ss(rbc_nonlinear_ss):
    model, ss_vals = _model_ss_values()
    rbc_nonlinear_ss.configure(
        observed_states=["Y", "C", "L"],
        measurement_error=["Y", "C", "L"],
        constant_params="auto",
        ss_obs_intercept=["Y", "C", "L"],
        verbose=False,
    )
    d, Z = _eval_obs_pieces(rbc_nonlinear_ss, model.parameters())

    expected = np.array([np.log(float(ss_vals[f"{v}_ss"])) for v in ("Y", "C", "L")])
    np.testing.assert_allclose(d, expected, rtol=1e-10)

    for i, name in enumerate(("Y", "C", "L")):
        idx = rbc_nonlinear_ss._orig_state_names.index(name)
        np.testing.assert_allclose(Z[i, idx], 1.0)
        np.testing.assert_allclose(Z[i].sum(), 1.0)


def test_ss_obs_intercept_zero_for_unmentioned_states(rbc_nonlinear_ss):
    model, ss_vals = _model_ss_values()
    rbc_nonlinear_ss.configure(
        observed_states=["Y", "C"],
        measurement_error=["Y", "C"],
        constant_params="auto",
        ss_obs_intercept=["Y"],
        verbose=False,
    )
    d, _ = _eval_obs_pieces(rbc_nonlinear_ss, model.parameters())
    assert d[0] == pytest.approx(np.log(float(ss_vals["Y_ss"])), rel=1e-10)
    assert d[1] == 0.0


def test_ss_obs_intercept_sum_aggregation_scales_intercept(rbc_nonlinear_ss):
    model, ss_vals = _model_ss_values()
    rbc_nonlinear_ss.configure(
        observed_states=["Y"],
        measurement_error=["Y"],
        constant_params="auto",
        ss_obs_intercept=["Y"],
        temporal_aggregation={"Y": "sum"},
        aggregation_period=4,
        verbose=False,
    )
    d, _ = _eval_obs_pieces(rbc_nonlinear_ss, model.parameters())
    assert d[0] == pytest.approx(4 * np.log(float(ss_vals["Y_ss"])), rel=1e-10)


def test_ss_obs_intercept_default_is_zero(rbc_nonlinear_ss):
    """Omitting ``ss_obs_intercept`` leaves the framework's default zero obs_intercept in place."""
    rbc_nonlinear_ss.configure(
        observed_states=["Y"],
        measurement_error=["Y"],
        constant_params="auto",
        verbose=False,
    )
    d = rbc_nonlinear_ss.ssm["obs_intercept"]
    fn = pytensor.function([], d, on_unused_input="ignore")
    np.testing.assert_allclose(fn(), np.zeros(rbc_nonlinear_ss.k_endog))


@pytest.mark.parametrize(
    "measurement_error, expected_diagonal",
    [(["Y", "K"], [0.25, 0.25]), (["K"], [0.0, 0.25]), (["Y"], [0.25, 0.0])],
    ids=["all", "second_only", "first_only"],
)
def test_measurement_error_lands_on_its_observed_state(rbc_statespace, measurement_error, expected_diagonal):
    rbc_statespace.configure(
        observed_states=["Y", "K"],
        measurement_error=measurement_error,
        solver="gensys",
        verbose=False,
    )
    H = rbc_statespace.ssm["obs_cov"]
    sigmas = pm.pytensorf.inputvars([H])
    fn = pytensor.function(sigmas, H)
    np.testing.assert_allclose(fn(*[0.5] * len(sigmas)), np.diag(expected_diagonal))


def test_ss_obs_intercept_unknown_state_raises(rbc_nonlinear_ss):
    with pytest.raises(ValueError, match="not in observed_states"):
        rbc_nonlinear_ss.configure(
            observed_states=["Y"],
            measurement_error=["Y"],
            constant_params="auto",
            ss_obs_intercept=["NotObserved"],
            verbose=False,
        )


@pytest.mark.parametrize(
    "kwargs,exception,match",
    [
        pytest.param(
            {"observation_equations": {"Y": "log(Y[])"}, "ss_obs_intercept": ["Y"]},
            ValueError,
            "appear in both observation_equations and ss_obs_intercept",
            id="overlap_with_ss_obs_intercept",
        ),
        pytest.param(
            {"observation_equations": {"NotObserved": "log(Y[])"}},
            ValueError,
            "not in observed_states",
            id="key_not_in_observed_states",
        ),
        pytest.param(
            {"observation_equations": {"Y": "log(NotAVariable[])"}},
            ValueError,
            "unknown model variable",
            id="unknown_variable",
        ),
        pytest.param(
            {"observation_equations": {"Y": "log(Y[]) + not_a_param"}},
            ValueError,
            "unknown symbol",
            id="unknown_symbol",
        ),
        pytest.param(
            {"observation_equations": {"Y": "log(Y[1])"}},
            ValueError,
            "lead reference",
            id="lead_reference",
        ),
    ],
)
def test_observation_equations_validation_errors(rbc_nonlinear_ss, kwargs, exception, match):
    with pytest.raises(exception, match=match):
        rbc_nonlinear_ss.configure(
            observed_states=["Y"],
            measurement_error=["Y"],
            constant_params="auto",
            verbose=False,
            **kwargs,
        )


@pytest.mark.filterwarnings("ignore:Provided data contains missing values")
def test_observation_equations_aggregation_produces_finite_logp(rbc_nonlinear_ss):
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["dlog_Y_annual"],
        measurement_error=["dlog_Y_annual"],
        constant_params="auto",
        observation_equations={"dlog_Y_annual": "log(Y[]) - log(Y[-1])"},
        temporal_aggregation={"dlog_Y_annual": "sum"},
        aggregation_period=4,
        verbose=False,
    )
    rng = np.random.default_rng(11)
    n = 32
    idx = pd.date_range("2000-01-01", periods=n, freq="QS")
    data = pd.DataFrame(np.nan, index=idx, columns=["dlog_Y_annual"])
    # Annual observations land at the last quarter of each year.
    data.iloc[3::4, 0] = rng.normal(scale=0.02, size=n // 4)
    with pm.Model() as m:
        ss_mod.to_pymc()
        pm.Gamma("sigma_epsilon_A", alpha=2, beta=100)
        pm.Gamma("error_sigma_dlog_Y_annual", alpha=2, beta=100)
        ss_mod.build_statespace_graph(data, add_norm_check=False)
        logp = m.compile_logp()(m.initial_point())
    assert np.isfinite(logp)


def test_observation_coefficients_are_in_sorted_order(rbc_nonlinear_ss):
    """Set order follows the per-process hash seed. A fixed order keeps the graph, and its numba cache key, stable."""
    rbc_nonlinear_ss.configure(observed_states=["Y"], measurement_error=["Y"], constant_params="auto", verbose=False)
    expression = rbc_nonlinear_ss._parse_observation_equation("obs", "log(Y[]) - log(Y[-1]) + log(C[]) - log(I[-1])")

    _, coeffs = rbc_nonlinear_ss._linearize_observation_equation(expression)

    assert list(coeffs) == sorted(coeffs)


def test_observation_equations_produce_finite_logp(rbc_nonlinear_ss):
    """Two simultaneous observation equations flow through to a finite Kalman likelihood."""
    rbc_nonlinear_ss.configure(
        observed_states=["Y", "C"],
        measurement_error=["Y", "C"],
        constant_params="auto",
        observation_equations={"Y": "log(C[] + I[])", "C": "log(C[])"},
        verbose=False,
    )
    rng = np.random.default_rng(42)
    n = 30
    idx = pd.date_range("2000-01-01", periods=n, freq="QS")
    data = pd.DataFrame(rng.normal(scale=0.1, size=(n, 2)), index=idx, columns=["Y", "C"])
    with pm.Model() as m:
        rbc_nonlinear_ss.to_pymc()
        pm.Gamma("sigma_epsilon_A", alpha=2, beta=100)
        pm.Gamma("error_sigma_Y", alpha=2, beta=100)
        pm.Gamma("error_sigma_C", alpha=2, beta=100)
        rbc_nonlinear_ss.build_statespace_graph(data, add_norm_check=False)
        logp = m.compile_logp()(m.initial_point())
    assert np.isfinite(logp)


def _obs_eq_logp(ss_mod, obs_name, data, point=None):
    """
    Build the pymc statespace graph for ``ss_mod`` and return ``(logp, point)``.

    The shock and measurement-error standard deviations get identical priors in both representations, so reusing
    ``point`` across models evaluates the log-likelihood at exactly the same parameter values.
    """
    with pm.Model() as m:
        ss_mod.to_pymc()
        pm.Gamma("sigma_epsilon_A", alpha=2, beta=100)
        pm.Gamma(f"error_sigma_{obs_name}", alpha=2, beta=100)
        ss_mod.build_statespace_graph(data, add_norm_check=False)
        ip = m.initial_point() if point is None else point
        logp = m.compile_logp()(ip)
    return logp, ip


@pytest.mark.parametrize(
    "obs_name, obs_eq, ss_intercept",
    [
        pytest.param("Y_obs", "log(Y[])", True, id="contemporaneous"),
        pytest.param("dY_obs", "log(Y[]) - log(Y[-1])", False, id="first_difference"),
    ],
)
def test_observation_equation_matches_model_variable_equivalent(obs_name, obs_eq, ss_intercept, rbc_nonlinear_ss):
    """
    An observation equation gives the same Kalman likelihood as the Dynare way.

    The observation equation linearizes ``obs_eq`` into ``Z`` and appends an observation-lag block to ``T`` for any
    lagged terms. The reference gcn ``rbc_2_block_obs_eq.gcn`` carries the series as a level-linearized model
    identity observed through a plain selector. The two representations have different state dimensions but
    imply the same distribution over the observable, so the log-likelihoods agree.
    """
    rng = np.random.default_rng(0)
    n = 50
    idx = pd.date_range("2000-01-01", periods=n, freq="QS")
    center = np.log(3.0) if ss_intercept else 0.0
    data = pd.DataFrame(center + rng.normal(scale=0.05, size=(n, 1)), index=idx, columns=[obs_name])

    dm = rbc_nonlinear_ss
    dm.configure(
        observed_states=[obs_name],
        measurement_error=[obs_name],
        constant_params="auto",
        observation_equations={obs_name: obs_eq},
        verbose=False,
    )
    logp_dm, point = _obs_eq_logp(dm, obs_name, data)

    dyn = statespace_from_gcn(TEST_GCNS / OBS_EQ_GCN, not_loglin_variables=["Y_obs", "dY_obs"], verbose=False)
    dyn.configure(
        observed_states=[obs_name],
        measurement_error=[obs_name],
        constant_params="auto",
        ss_obs_intercept=[obs_name] if ss_intercept else None,
        verbose=False,
    )
    logp_dyn, _ = _obs_eq_logp(dyn, obs_name, data, point=point)

    # The obs-equation representation has fewer states.
    assert dm.k_states < dyn.k_states
    np.testing.assert_allclose(logp_dm, logp_dyn, rtol=1e-7, atol=1e-7)


def _build_expected_Z(ss_mod, per_period_coeffs, agg_method, agg_period):
    """Broadcast per-period coefficients across the aggregation window into a ``(k_endog, k_states)`` array."""
    Z = np.zeros((ss_mod.k_endog, ss_mod.k_states))
    if agg_method == "sum":
        n_periods, weight = agg_period, 1.0
    elif agg_method == "mean":
        n_periods, weight = agg_period, 1.0 / agg_period
    else:
        n_periods, weight = 1, 1.0

    for (vname, lag), coeff in per_period_coeffs.items():
        for d in range(n_periods):
            effective_lag = lag - d
            col = (
                ss_mod._orig_state_names.index(vname)
                if effective_lag == 0
                else ss_mod._obs_lag_column(vname, effective_lag)
            )
            Z[0, col] += weight * coeff
    return Z


def _ss_floats():
    ss = load_and_cache_model(NL_GCN).steady_state(verbose=False, progressbar=False)
    return {key.removesuffix("_ss"): float(val) for key, val in ss.items()}


def _params_at_calib():
    return load_and_cache_model(NL_GCN).parameters()


# Each entry is (eq_string, coeffs_fn, intercept_fn, agg, period, expected_depths). ``coeffs_fn(ss, params)`` returns
# the per-period linearized coefficients before any aggregation broadcasting and ``intercept_fn(ss, params)`` the
# per-period intercept. The test does the broadcasting and the scaling.
_BATTERY = [
    pytest.param(
        "log(Y[])",
        lambda ss, p: {("Y", 0): 1.0},
        lambda ss, p: np.log(ss["Y"]),
        None,
        1,
        {},
        id="trivial_log_Y",
    ),
    pytest.param(
        "2 * log(Y[])",
        lambda ss, p: {("Y", 0): 2.0},
        lambda ss, p: 2.0 * np.log(ss["Y"]),
        None,
        1,
        {},
        id="scaled_log_Y",
    ),
    pytest.param(
        "log(Y[]) - log(C[])",
        lambda ss, p: {("Y", 0): 1.0, ("C", 0): -1.0},
        lambda ss, p: np.log(ss["Y"]) - np.log(ss["C"]),
        None,
        1,
        {},
        id="log_ratio_Y_over_C",
    ),
    pytest.param(
        "log(Y[] + C[])",
        lambda ss, p: {
            ("Y", 0): ss["Y"] / (ss["Y"] + ss["C"]),
            ("C", 0): ss["C"] / (ss["Y"] + ss["C"]),
        },
        lambda ss, p: np.log(ss["Y"] + ss["C"]),
        None,
        1,
        {},
        id="log_of_sum",
    ),
    pytest.param(
        "log(Y[]) + alpha",
        lambda ss, p: {("Y", 0): 1.0},
        lambda ss, p: np.log(ss["Y"]) + p["alpha"],
        None,
        1,
        {},
        id="intercept_with_parameter",
    ),
    pytest.param(
        "log(Y[]) - log(Y[ss])",
        lambda ss, p: {("Y", 0): 1.0},
        lambda ss, p: 0.0,
        None,
        1,
        {},
        id="steady_state_reference",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-1])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -1.0},
        lambda ss, p: 0.0,
        None,
        1,
        {"Y": 1},
        id="first_difference_Y",
    ),
    pytest.param(
        "log(Y[-1])",
        lambda ss, p: {("Y", -1): 1.0},
        lambda ss, p: np.log(ss["Y"]),
        None,
        1,
        {"Y": 1},
        id="lag_only_no_current",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-2])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -2): -1.0},
        lambda ss, p: 0.0,
        None,
        1,
        {"Y": 2},
        id="depth_2_difference",
    ),
    pytest.param(
        "log(Y[]) - 2 * log(Y[-1]) + log(Y[-2])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -2.0, ("Y", -2): 1.0},
        lambda ss, p: 0.0,
        None,
        1,
        {"Y": 2},
        id="second_difference",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-1]) + log(A[])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -1.0, ("A", 0): 1.0},
        lambda ss, p: np.log(ss["A"]),
        None,
        1,
        {"Y": 1},
        id="bgp_growth_rate_with_trend",
    ),
    pytest.param(
        "log(Y[])",
        lambda ss, p: {("Y", 0): 1.0},
        lambda ss, p: np.log(ss["Y"]),
        "sum",
        4,
        {"Y": 3},
        id="sum_agg_contemporaneous",
    ),
    pytest.param(
        "log(Y[])",
        lambda ss, p: {("Y", 0): 1.0},
        lambda ss, p: np.log(ss["Y"]),
        "mean",
        4,
        {"Y": 3},
        id="mean_agg_contemporaneous",
    ),
    pytest.param(
        "log(Y[] + C[])",
        lambda ss, p: {
            ("Y", 0): ss["Y"] / (ss["Y"] + ss["C"]),
            ("C", 0): ss["C"] / (ss["Y"] + ss["C"]),
        },
        lambda ss, p: np.log(ss["Y"] + ss["C"]),
        "sum",
        2,
        {"Y": 1, "C": 1},
        id="sum_agg_log_of_sum",
    ),
    pytest.param(
        "log(C[] + I[])",
        lambda ss, p: {
            ("C", 0): ss["C"] / (ss["C"] + ss["I"]),
            ("I", 0): ss["I"] / (ss["C"] + ss["I"]),
        },
        lambda ss, p: np.log(ss["C"] + ss["I"]),
        "sum",
        4,
        {"C": 3, "I": 3},
        id="sum_agg_two_variable_broadcast",
    ),
    pytest.param(
        "log(C[] + I[])",
        lambda ss, p: {
            ("C", 0): ss["C"] / (ss["C"] + ss["I"]),
            ("I", 0): ss["I"] / (ss["C"] + ss["I"]),
        },
        lambda ss, p: np.log(ss["C"] + ss["I"]),
        "mean",
        4,
        {"C": 3, "I": 3},
        id="mean_agg_two_variable_broadcast",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-1])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -1.0},
        lambda ss, p: 0.0,
        "sum",
        4,
        {"Y": 4},
        id="sum_agg_first_difference_telescopes_4",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-1])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -1.0},
        lambda ss, p: 0.0,
        "sum",
        2,
        {"Y": 2},
        id="sum_agg_first_difference_telescopes_2",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-1])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -1.0},
        lambda ss, p: 0.0,
        "mean",
        4,
        {"Y": 4},
        id="mean_agg_first_difference_telescopes",
    ),
    pytest.param(
        "log(Y[-1])",
        lambda ss, p: {("Y", -1): 1.0},
        lambda ss, p: np.log(ss["Y"]),
        "sum",
        3,
        {"Y": 3},
        id="sum_agg_lag_only",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-2])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -2): -1.0},
        lambda ss, p: 0.0,
        "sum",
        2,
        {"Y": 3},
        id="sum_agg_two_step_difference",
    ),
    pytest.param(
        "log(Y[]) - log(Y[-1])",
        lambda ss, p: {("Y", 0): 1.0, ("Y", -1): -1.0},
        lambda ss, p: 0.0,
        "last",
        4,
        {"Y": 1},
        id="last_agg_first_difference",
    ),
    pytest.param(
        "log(Y[])",
        lambda ss, p: {("Y", 0): 1.0},
        lambda ss, p: np.log(ss["Y"]),
        "first",
        4,
        {},
        id="first_agg_contemporaneous",
    ),
]


@pytest.mark.parametrize("obs_eq, coeffs_fn, intercept_fn, agg, period, depths", _BATTERY)
def test_observation_equation_Z_matches_analytical_expectation(
    obs_eq,
    coeffs_fn,
    intercept_fn,
    agg,
    period,
    depths,
    rbc_nonlinear_ss,
):
    """Z and the intercept match a hand-computed reference for a battery of observation equations."""
    name = "y_obs"
    cfg = {
        "observed_states": [name],
        "measurement_error": [name],
        "constant_params": "auto",
        "observation_equations": {name: obs_eq},
        "verbose": False,
    }
    if agg is not None:
        cfg["temporal_aggregation"] = {name: agg}
        cfg["aggregation_period"] = period

    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(**cfg)

    assert ss_mod._obs_lag_depths == depths

    ss = _ss_floats()
    params = _params_at_calib()
    per_period_coeffs = coeffs_fn(ss, params)
    per_period_intercept = float(intercept_fn(ss, params))

    expected_Z = _build_expected_Z(ss_mod, per_period_coeffs, agg, period)
    expected_d = period * per_period_intercept if agg == "sum" else per_period_intercept

    d, Z = _eval_obs_pieces(ss_mod, params)
    np.testing.assert_allclose(Z, expected_Z, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(d[0], expected_d, rtol=1e-10, atol=1e-12)


def test_deviations_to_levels_relevels_each_draw_at_its_own_steady_state():
    """
    ``Y`` is excluded from logs, ``TC`` and ``U`` are in levels by sign, and ``beta`` is a constant parameter.

    Summing ``Y`` adds cumulator states, which have no level, so the result holds the model variables only and
    one draw of it starts a perfect-foresight path directly.
    """
    ss_mod = statespace_from_gcn(TEST_GCNS / NL_GCN, not_loglin_variables=["Y"], verbose=False)
    ss_mod.configure(
        observed_states=["Y"],
        measurement_error=["Y"],
        constant_params=["beta"],
        temporal_aggregation={"Y": "sum"},
        verbose=False,
    )
    model = load_and_cache_model(NL_GCN)
    alphas = [0.33, 0.37]
    calibration = {name: ss_mod.param_dict.get(name, 0.01) for name in ss_mod.param_names}
    draws = xr.Dataset(
        {name: (("chain", "draw"), [[value, value]]) for name, value in calibration.items()}
        | {"alpha": (("chain", "draw"), [alphas])},
        coords={"chain": [0], "draw": [0, 1]},
    )
    states = list(ss_mod.coords[ALL_STATE_DIM])
    samples = xr.Dataset(
        {
            "smoothed_posterior": (("chain", "draw", "time", ALL_STATE_DIM), np.full((1, 2, 3, len(states)), 0.01)),
            "smoothed_posterior_observed": (("chain", "draw", "time"), np.zeros((1, 2, 3))),
        },
        coords={"chain": [0], "draw": [0, 1], "time": np.arange(3), ALL_STATE_DIM: states},
    )

    levels = ss_mod.deviations_to_levels(samples, draws)

    for draw, alpha in enumerate(alphas):
        solution = model.solve_model(
            return_matrices=False, solver="gensys", not_loglin_variables=["Y"], verbose=False, alpha=alpha
        )
        expected = solution.to_levels(np.full(len(solution.variable_names), 0.01))
        actual = (
            levels["smoothed_posterior"].isel(chain=0, draw=draw, time=0).sel({ALL_STATE_DIM: solution.variable_names})
        )
        np.testing.assert_allclose(actual.values, expected)

    assert ss_mod._cumulator_state_names
    assert list(levels[ALL_STATE_DIM].values) == [variable.base_name for variable in model.variables]
    xr.testing.assert_equal(levels["smoothed_posterior_observed"], samples["smoothed_posterior_observed"])
    xr.testing.assert_equal(
        ss_mod.deviations_to_levels(samples["smoothed_posterior"], draws), levels["smoothed_posterior"]
    )

    start = levels["smoothed_posterior"].isel(chain=0, draw=0, time=0)
    _trajectory, result = solve_perfect_foresight(
        model, simulation_length=20, initial_conditions=start, steady_state_kwargs={"alpha": alphas[0]}
    )
    assert result.success


@pytest.mark.parametrize(
    ("group", "sample_draws", "match"),
    [("prior", [0], r"no 'prior' group.*Its groups are: posterior"), ("posterior", [0, 7], r"draw \[7\]")],
    ids=["missing_group", "draw_without_parameters"],
)
def test_deviations_to_levels_rejects_draws_it_cannot_match(rbc_nonlinear_ss, group, sample_draws, match):
    """Either mismatch would otherwise re-level samples at the wrong draws, or drop some, with no error."""
    rbc_nonlinear_ss.configure(observed_states=["Y"], measurement_error=["Y"], verbose=False)
    calibration = {name: rbc_nonlinear_ss.param_dict.get(name, 0.01) for name in rbc_nonlinear_ss.param_names}
    posterior = xr.Dataset(
        {name: (("chain", "draw"), [[value]]) for name, value in calibration.items()},
        coords={"chain": [0], "draw": [0]},
    )
    samples = xr.DataArray(
        np.zeros((1, len(sample_draws))), dims=("chain", "draw"), coords={"chain": [0], "draw": sample_draws}
    )

    with pytest.raises(ValueError, match=match):
        rbc_nonlinear_ss.deviations_to_levels(samples, xr.DataTree.from_dict({"posterior": posterior}), group=group)


@pytest.mark.include_nk
def test_log_linear_treatment_matches_the_solved_linearization():
    """``TC`` is declared negative and ``U`` has no sign assumption and a negative steady state."""
    ss_mod = statespace_from_gcn(TEST_GCNS / "full_nk.gcn", not_loglin_variables=["Y"], verbose=False)
    solution = load_and_cache_model("full_nk.gcn").solve_model(
        return_matrices=False, solver="gensys", not_loglin_variables=["Y"], verbose=False
    )

    treatment = ss_mod.log_linear_treatment
    in_logs = [
        treatment[name] == "log" or (treatment[name] == "by_sign" and steady_state > 0)
        for name, steady_state in zip(solution.variable_names, solution.steady_state, strict=True)
    ]

    np.testing.assert_array_equal(in_logs, solution.log_linearized)
    assert (treatment["Y"], treatment["TC"], treatment["U"]) == ("level", "level", "by_sign")


@pytest.mark.include_nk
def test_an_observation_of_a_negative_steady_state_variable_stays_in_levels():
    """``U`` has no sign assumption and a negative steady state, so the observation sees a level deviation."""
    model = load_and_cache_model("full_nk.gcn")
    ss_mod = statespace_from_gcn(TEST_GCNS / "full_nk.gcn", verbose=False)
    ss_mod.configure(
        observed_states=["u_obs"],
        measurement_error=["u_obs"],
        constant_params="auto",
        observation_equations={"u_obs": "U[]"},
        verbose=False,
    )
    u_ss = float(model.steady_state(verbose=False, progressbar=False)["U_ss"])

    d, Z = _eval_obs_pieces(ss_mod, model.parameters())

    assert u_ss < 0
    np.testing.assert_allclose(d[0], u_ss)
    np.testing.assert_allclose(Z[0, ss_mod._orig_state_names.index("U")], 1.0)


@pytest.mark.parametrize(
    ("treatment", "v_ss", "expected"),
    [("log", 2.0, np.log(2.0)), ("level", -2.0, -2.0), ("by_sign", 2.0, np.log(2.0)), ("by_sign", -2.0, -2.0)],
)
def test_steady_state_intercept_follows_the_state_units(treatment, v_ss, expected):
    """At a negative steady state the unused log branch must not put NaN into the gradient."""
    v = pt.dscalar("v")
    intercept = _steady_state_intercept(v, treatment=treatment)
    value, gradient = pytensor.function([v], [intercept, pytensor.grad(intercept, v)])(v_ss)

    np.testing.assert_allclose(value, expected)
    assert np.isfinite(gradient)


def test_observation_equation_level_linearized_variable_coefficient():
    r"""
    A level-linearized variable linearizes with the plain derivative and no ``v_ss`` chain-rule factor.

    Every other observation-equation test uses log-linearized variables, where ``log(Y)`` has unit coefficient. Here
    ``Y`` is level-linearized, so the state holds ``Y - Y_ss`` and the coefficient of ``log(Y)`` is
    :math:`\\partial \\log Y / \\partial Y = 1 / Y_{ss}`.
    """
    ss_mod = statespace_from_gcn(TEST_GCNS / NL_GCN, not_loglin_variables=["Y"], verbose=False)
    ss_mod.configure(
        observed_states=["y_obs"],
        measurement_error=["y_obs"],
        constant_params="auto",
        observation_equations={"y_obs": "log(Y[])"},
        verbose=False,
    )
    ss = _ss_floats()
    d, Z = _eval_obs_pieces(ss_mod, _params_at_calib())
    y_idx = ss_mod._orig_state_names.index("Y")
    np.testing.assert_allclose(Z[0, y_idx], 1.0 / ss["Y"], rtol=1e-10)
    np.testing.assert_allclose(d[0], np.log(ss["Y"]), rtol=1e-10)


def test_multiple_obs_equations_share_lag_block_correctly(rbc_nonlinear_ss):
    """Two obs equations with overlapping lag depths share one lag chain, sized to the deeper one."""
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["fast", "slow"],
        measurement_error=["fast", "slow"],
        constant_params="auto",
        observation_equations={
            "fast": "log(Y[]) - log(Y[-1])",
            "slow": "log(Y[]) - log(Y[-3])",
        },
        verbose=False,
    )
    assert ss_mod._obs_lag_depths == {"Y": 3}

    d, Z = _eval_obs_pieces(ss_mod, _params_at_calib())

    y_orig = ss_mod._orig_state_names.index("Y")
    y_lag1 = ss_mod._obs_lag_column("Y", -1)
    y_lag2 = ss_mod._obs_lag_column("Y", -2)
    y_lag3 = ss_mod._obs_lag_column("Y", -3)

    # ``fast`` row: +1 on Y, -1 on lag1, zero on lag2, lag3.
    np.testing.assert_allclose(Z[0, y_orig], 1.0)
    np.testing.assert_allclose(Z[0, y_lag1], -1.0)
    np.testing.assert_allclose(Z[0, y_lag2], 0.0)
    np.testing.assert_allclose(Z[0, y_lag3], 0.0)
    # ``slow`` row: +1 on Y, zero on lag1, lag2, -1 on lag3.
    np.testing.assert_allclose(Z[1, y_orig], 1.0)
    np.testing.assert_allclose(Z[1, y_lag1], 0.0)
    np.testing.assert_allclose(Z[1, y_lag2], 0.0)
    np.testing.assert_allclose(Z[1, y_lag3], -1.0)
    np.testing.assert_allclose(d, [0.0, 0.0], atol=1e-12)


def test_multiple_obs_equations_different_variables_independent_chains(rbc_nonlinear_ss):
    """Each variable referenced at a lag gets its own independent lag chain, with no cross-contamination."""
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["Y_diff", "C_diff"],
        measurement_error=["Y_diff", "C_diff"],
        constant_params="auto",
        observation_equations={
            "Y_diff": "log(Y[]) - log(Y[-1])",
            "C_diff": "log(C[]) - log(C[-2])",
        },
        verbose=False,
    )
    assert ss_mod._obs_lag_depths == {"Y": 1, "C": 2}

    d, Z = _eval_obs_pieces(ss_mod, _params_at_calib())
    np.testing.assert_allclose(d, [0.0, 0.0], atol=1e-12)

    y_orig = ss_mod._orig_state_names.index("Y")
    c_orig = ss_mod._orig_state_names.index("C")

    np.testing.assert_allclose(Z[0, y_orig], 1.0)
    np.testing.assert_allclose(Z[0, ss_mod._obs_lag_column("Y", -1)], -1.0)
    np.testing.assert_allclose(Z[1, c_orig], 1.0)
    np.testing.assert_allclose(Z[1, ss_mod._obs_lag_column("C", -2)], -1.0)
    np.testing.assert_allclose(Z[1, ss_mod._obs_lag_column("C", -1)], 0.0)

    # Y's lag slots do not appear in C's row, and C's do not appear in Y's.
    np.testing.assert_allclose(Z[0, ss_mod._obs_lag_column("C", -1)], 0.0)
    np.testing.assert_allclose(Z[0, ss_mod._obs_lag_column("C", -2)], 0.0)
    np.testing.assert_allclose(Z[1, ss_mod._obs_lag_column("Y", -1)], 0.0)


def test_obs_equation_alongside_pure_selector_observation(rbc_nonlinear_ss):
    """Mixing an obs-equation series with a pure-selector observation gives independent rows."""
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["L", "Y_diff"],
        measurement_error=["L", "Y_diff"],
        constant_params="auto",
        observation_equations={"Y_diff": "log(Y[]) - log(Y[-1])"},
        verbose=False,
    )

    d, Z = _eval_obs_pieces(ss_mod, _params_at_calib())

    l_idx = ss_mod._orig_state_names.index("L")
    y_idx = ss_mod._orig_state_names.index("Y")
    y_lag1 = ss_mod._obs_lag_column("Y", -1)

    # Selector row for L: identity selector, zero intercept.
    np.testing.assert_allclose(Z[0, l_idx], 1.0)
    np.testing.assert_allclose(Z[0].sum(), 1.0)  # only L contributes
    np.testing.assert_allclose(d[0], 0.0, atol=1e-12)

    # Obs-equation row for Y_diff: +1 on Y, -1 on Y_lag1.
    np.testing.assert_allclose(Z[1, y_idx], 1.0)
    np.testing.assert_allclose(Z[1, y_lag1], -1.0)
    np.testing.assert_allclose(d[1], 0.0, atol=1e-12)


def test_observation_equations_lag_states_have_zero_selection_rows(rbc_nonlinear_ss):
    """Obs-eq lag states are deterministic shifts, so their rows of R are all zero."""
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["Y_diff"],
        measurement_error=["Y_diff"],
        constant_params="auto",
        observation_equations={"Y_diff": "log(Y[]) - log(Y[-1])"},
        verbose=False,
    )
    R_aug = _evaluate_at(ss_mod, ss_mod.ssm["selection"], _params_at_calib())
    y_lag1 = ss_mod._obs_lag_starts["Y"]
    np.testing.assert_allclose(R_aug[y_lag1], 0.0)


def test_observation_equations_lag_chain_propagates_correctly(rbc_nonlinear_ss):
    """
    After simulating the augmented dynamics, the lag-k slot holds the parent variable from k steps ago.

    A static inspection of the rows of T would miss an off-by-one error in the ``F_lag`` and ``C_lag`` blocks.
    """
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["dlog_Y"],
        measurement_error=["dlog_Y"],
        constant_params="auto",
        observation_equations={"dlog_Y": "log(Y[]) - log(Y[-3])"},
        verbose=False,
    )
    T_aug = _evaluate_at(ss_mod, ss_mod.ssm["transition"], _params_at_calib())

    rng = np.random.default_rng(0)
    x = np.zeros(T_aug.shape[0])
    x[: ss_mod._k_model_states] = rng.normal(0, 0.1, size=ss_mod._k_model_states)

    y_orig = ss_mod._orig_state_names.index("Y")
    history_Y = [x[y_orig]]
    for _ in range(4):
        x = T_aug @ x
        history_Y.append(x[y_orig])

    for k in range(1, 4):
        np.testing.assert_allclose(x[ss_mod._obs_lag_column("Y", -k)], history_Y[-1 - k], rtol=1e-10)


def test_observation_equation_simplifies_to_zero_produces_zero_row(rbc_nonlinear_ss):
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["dummy"],
        measurement_error=["dummy"],
        constant_params="auto",
        observation_equations={"dummy": "log(Y[]) - log(Y[])"},
        verbose=False,
    )
    assert ss_mod._obs_lag_depths == {}

    d, Z = _eval_obs_pieces(ss_mod, _params_at_calib())
    np.testing.assert_allclose(d[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(Z[0], 0.0, atol=1e-12)


def test_observation_equations_carry_model_variable_assumptions(open_rbc_statespace):
    """
    Observation equations on a model whose variables carry ``positive`` assumptions linearize correctly.

    Sympy equality includes assumptions, so a parsed ``v[]`` without the model's assumptions would not match
    ``self.variables[i]`` and the linearization's ``xreplace`` would leave the raw time-t symbol in place. Evaluating
    the intercept then fails with ``MissingInputError``.
    """
    ss_mod = open_rbc_statespace
    ss_mod.configure(
        observed_states=["Y_obs"],
        measurement_error=["Y_obs"],
        constant_params="auto",
        observation_equations={"Y_obs": "log(Y[])"},
        verbose=False,
    )
    model = load_and_cache_model("open_rbc.gcn")
    d = _evaluate_at(ss_mod, ss_mod.ssm["obs_intercept"], model.parameters())
    Y_ss = float(model.steady_state(verbose=False, progressbar=False)["Y_ss"])
    np.testing.assert_allclose(d[0], np.log(Y_ss), rtol=1e-10)


def test_constant_params_baked_into_ss_obs_intercept():
    """
    Constant parameters are baked into an intercept that comes from the ``ss_obs_intercept`` branch.

    That branch reads ``steady_state_mapping`` directly, which is in the free parameter placeholders, so it needs
    its own constant substitution.
    """
    ss_mod = statespace_from_gcn(TEST_GCNS / "full_nk.gcn", verbose=False)
    ss_mod.configure(
        observed_states=["Y", "C", "L"],
        measurement_error=["Y", "C", "L"],
        constant_params=[p for p in ss_mod.param_dict if p not in ss_mod.param_priors],
        ss_obs_intercept=["L"],
        verbose=False,
    )

    d = ss_mod.ssm["obs_intercept"]
    free_leaves = {a.name for a in ancestors([d]) if a.owner is None and a.name and not isinstance(a, TensorConstant)}
    leaked = free_leaves & set(ss_mod.constant_parameters)
    assert not leaked, f"Constant params leaked as free inputs of obs_intercept: {sorted(leaked)}"


def test_constant_params_baked_into_observation_equations(rbc_nonlinear_ss):
    """
    A ``constant_params`` parameter inside an observation equation is baked in and not left a free input.

    A free input would have no PyMC variable to bind to when the Kalman likelihood is compiled. The battery's
    ``intercept_with_parameter`` case covers the baked value.
    """
    ss_mod = rbc_nonlinear_ss
    ss_mod.configure(
        observed_states=["Y"],
        measurement_error=["Y"],
        constant_params=["alpha"],
        observation_equations={"Y": "log(Y[]) + alpha"},
        verbose=False,
    )

    d = ss_mod.ssm["obs_intercept"]
    free_leaves = {a.name for a in ancestors([d]) if a.owner is None and a.name and not isinstance(a, TensorConstant)}
    assert "alpha" not in free_leaves


@pytest.fixture(scope="module")
def autocorrelation_setup(rbc_statespace):
    """Configure the shared RBC state space for mixed frequency and build a small fake posterior."""
    ss_mod = rbc_statespace
    ss_mod.configure(
        observed_states=["Y", "K"],
        measurement_error=["Y", "K"],
        temporal_aggregation={"Y": "sum"},
        solver="gensys",
        verbose=False,
    )
    with pm.Model():
        ss_mod.to_pymc()
        pm.Gamma("error_sigma_Y", alpha=2, beta=100)
        pm.Gamma("error_sigma_K", alpha=2, beta=100)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ss_mod.build_statespace_graph(np.full((40, 2), np.nan), add_norm_check=False)

    calib = load_and_cache_model("rbc_linearized.gcn").parameters()
    rng = np.random.default_rng(0)
    posterior = xr.Dataset(
        {
            name: (
                ("chain", "draw"),
                (float(calib[name]) if name in calib else 0.01) + 1e-4 * rng.standard_normal((2, 8)),
            )
            for name in ss_mod.param_names
        },
        coords={"chain": np.arange(2), "draw": np.arange(8)},
    )
    return ss_mod, posterior


def test_sample_autocorrelation_matrices_shape_and_normalization(autocorrelation_setup):
    ss_mod, posterior = autocorrelation_setup

    latent = ss_mod.sample_autocorrelation_matrices(posterior, n_lags=6)
    assert latent.dims == ("chain", "draw", "lag", "state", "state_aux")
    assert latent.sizes["lag"] == 7
    assert float(np.abs(latent).max()) <= 1.0 + 1e-6

    diag0 = latent.isel(lag=0).mean(["chain", "draw"]).values
    np.testing.assert_allclose(np.diag(diag0), 1.0, atol=1e-6)

    observed = ss_mod.sample_autocorrelation_matrices(posterior, n_lags=6, observed=True, lag_step=4)
    assert observed.dims == ("chain", "draw", "lag", "observed_state", "observed_state_aux")
    obs_diag0 = observed.isel(lag=0).mean(["chain", "draw"]).values
    np.testing.assert_allclose(np.diag(obs_diag0), 1.0, atol=1e-6)


def test_sample_autocorrelation_lag_step_subsamples_lags(autocorrelation_setup):
    ss_mod, posterior = autocorrelation_setup

    # Both lag k at lag_step=2 and lag 2k at lag_step=1 are T^(2k) @ Sigma.
    step_1 = ss_mod.sample_autocorrelation_matrices(posterior, n_lags=8).mean(["chain", "draw"])
    step_2 = ss_mod.sample_autocorrelation_matrices(posterior, n_lags=4, lag_step=2).mean(["chain", "draw"])
    np.testing.assert_allclose(step_2.values, step_1.isel(lag=slice(None, None, 2)).values, atol=1e-5)


def test_sample_autocorrelation_matches_analytical_acf(autocorrelation_setup):
    """The sampled latent ACF reproduces the analytical ``autocorrelation_matrix`` at a single calibrated draw."""
    ss_mod, _ = autocorrelation_setup
    model = load_and_cache_model("rbc_linearized.gcn")
    calib = model.parameters()

    # A degenerate posterior (one draw at the calibrated values) makes the comparison exact.
    degenerate = xr.Dataset(
        {
            name: (("chain", "draw"), np.full((1, 1), float(calib[name]) if name in calib else 0.01))
            for name in ss_mod.param_names
        },
        coords={"chain": [0], "draw": [0]},
    )

    analytical = autocorrelation_matrix(model, shock_cov_matrix=np.eye(1) * 0.01, return_xr=True, verbose=False)
    n_lags = analytical.sizes["lag"]
    sampled = ss_mod.sample_autocorrelation_matrices(degenerate, n_lags=n_lags).isel(chain=0, draw=0)

    for variable in analytical.coords["variable"].values:
        np.testing.assert_allclose(
            sampled.sel(state=variable, state_aux=variable).isel(lag=slice(0, n_lags)).values,
            analytical.sel(variable=variable, variable_aux=variable).values,
            atol=1e-4,
        )


@pytest.fixture(scope="module")
def two_shock_order_2_statespace():
    return statespace_from_gcn(TEST_GCNS / "one_block_1_ss_2shock.gcn", order=2, verbose=False)


@pytest.fixture(scope="module")
def two_shock_order_2_unjittered_statespace():
    """Build without covariance jitter, which the filter adds to every state, for exact likelihood checks."""
    return statespace_from_gcn(TEST_GCNS / "one_block_1_ss_2shock.gcn", order=2, cov_jitter=0.0, verbose=False)


TWO_SHOCK_COV = np.array([[1e-4, 2e-5], [2e-5, 4e-4]])
TWO_SHOCK_ERROR_SIGMAS = {"error_sigma_Y": 0.003, "error_sigma_C": 0.002}


TWO_SHOCK_EXACT_CONFIGURATION = {
    "observed_states": ["Y", "C"],
    "measurement_error": ["Y", "C"],
    "ss_obs_intercept": ["Y"],
    "constant_params": ["beta"],
    "full_shock_covariance": True,
    "verbose": False,
}


def _two_shock_exact_values():
    return dict(load_and_cache_model("one_block_1_ss_2shock.gcn").parameters()) | {
        "state_cov": TWO_SHOCK_COV,
        **TWO_SHOCK_ERROR_SIGMAS,
    }


def _two_shock_pruned_moments(n_lags):
    """Stationary mean and autocovariances of every variable of the second-order solution, by variable name."""
    model = load_and_cache_model("one_block_1_ss_2shock.gcn")
    solution = model.solve_model(order=2, verbose=False)
    mean, autocovariances = compile_pruned_second_order_moments()(
        ghx=solution.ghx,
        ghu=solution.ghu,
        ghxx=solution.ghxx,
        ghxu=solution.ghxu,
        ghuu=solution.ghuu,
        ghs2_operator=solution.ghs2_operator,
        shock_cov=TWO_SHOCK_COV,
        state_positions=solution.dr_order.lag_positions,
        n_lags=n_lags,
    )
    dr_names = [solution.variable_names[i] for i in solution.dr_order.var_order]
    return model, dr_names, mean, autocovariances


def _evaluate_with_shocks_at(ss_mod, outputs):
    """Evaluate ``outputs`` at the GCN parameter values and shock standard deviations of 0.01 and 0.02."""
    values = load_and_cache_model("one_block_1_ss_2shock.gcn").parameters() | {
        "sigma_epsilon_A": 0.01,
        "sigma_epsilon_B": 0.02,
    }
    names = [name for name in ss_mod.param_names if name in values]
    inputs = [ss_mod._name_to_variable[name] for name in names]
    return pytensor.function(inputs, outputs, on_unused_input="ignore")(*[values[name] for name in names])


def test_second_order_statespace_is_the_pruned_system_of_the_solved_model(two_shock_order_2_statespace):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["Y", "C"], measurement_error=["Y", "C"], verbose=False)
    names = ["state_intercept", "transition", "selection", "state_cov", "initial_state", "design"]
    intercept, transition, selection, innovation_cov, initial_state, design = _evaluate_with_shocks_at(
        ss_mod, [ss_mod.ssm[name] for name in names]
    )

    solution = load_and_cache_model("one_block_1_ss_2shock.gcn").solve_model(order=2, verbose=False)
    inputs = {
        "ghx": solution.ghx,
        "ghu": solution.ghu,
        "ghxx": solution.ghxx,
        "ghxu": solution.ghxu,
        "ghuu": solution.ghuu,
        "ghs2_operator": solution.ghs2_operator,
        "shock_cov": np.diag([0.01, 0.02]) ** 2,
        "state_positions": solution.dr_order.lag_positions,
    }
    expected = compile_pruned_second_order_system()(**inputs)
    mean, _ = compile_pruned_second_order_moments()(**inputs, n_lags=1)

    # The pruned system's rows follow the decision rule, so its states are matched to the statespace's by name.
    dr_names = [solution.variable_names[i] for i in solution.dr_order.var_order]
    lagged = [dr_names[i] for i in solution.dr_order.lag_positions]
    pruned_names = [
        *(f"{name}_first_order" for name in dr_names),
        *(f"{name}_second_order" for name in dr_names),
        *(f"{lagged[i]} * {lagged[j]}" for i, j in zip(*np.tril_indices(len(lagged)), strict=True)),
    ]
    model_order = [pruned_names.index(name) for name in ss_mod.state_names[: len(pruned_names)]]

    assert_allclose(intercept, expected[0][model_order], atol=1e-12)
    assert_allclose(transition, expected[1][model_order][:, model_order], atol=1e-10)
    assert_allclose(selection, expected[2][model_order], atol=1e-10)
    assert_allclose(innovation_cov, expected[3], rtol=1e-8, atol=1e-16)
    assert_allclose(design @ initial_state, mean[[dr_names.index(name) for name in ["Y", "C"]]], rtol=1e-8)


def test_second_order_likelihood_is_the_gaussian_density_of_the_stationary_moments(
    two_shock_order_2_unjittered_statespace,
):
    """
    Compare the filter's likelihood with the Gaussian density of the observations' exact moments.

    Started from its stationary distribution, the filter gives the Gaussian density with the exact mean and
    autocovariances of the observations, which the pruned moments compute without the filter.
    """
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    values = _two_shock_exact_values()
    n_periods = 6
    model, dr_names, mean, autocovariances = _two_shock_pruned_moments(n_lags=n_periods)

    observed = [dr_names.index(name) for name in ["Y", "C"]]
    log_steady_output = np.log(model.steady_state(verbose=False, progressbar=False)["Y_ss"])
    observed_mean = mean[observed] + np.array([log_steady_output, 0.0])
    observed_autocovariances = autocovariances[:, observed][:, :, observed]
    errors = np.diag([TWO_SHOCK_ERROR_SIGMAS["error_sigma_Y"], TWO_SHOCK_ERROR_SIGMAS["error_sigma_C"]]) ** 2

    blocks = [
        [observed_autocovariances[t - s] if t >= s else observed_autocovariances[s - t].T for s in range(n_periods)]
        for t in range(n_periods)
    ]
    stacked_cov = np.block(blocks) + np.kron(np.eye(n_periods), errors)
    data = observed_mean + np.random.default_rng(0).normal(scale=0.01, size=(n_periods, 2))
    expected = stats.multivariate_normal(np.tile(observed_mean, n_periods), stacked_cov).logpdf(data.ravel())

    frame = pd.DataFrame(data, columns=["Y", "C"], index=pd.date_range("2000-01-01", periods=n_periods, freq="QS"))
    with pm.Model(coords=ss_mod.coords) as m:
        for name in ss_mod.param_names:
            pm.Data(name, values[name], dims=ss_mod.param_dims.get(name))
        ss_mod.build_statespace_graph(frame, add_norm_check=False)

    assert_allclose(m.compile_logp()({}), expected, rtol=1e-8)


def test_second_order_observed_autocorrelations_are_those_of_the_pruned_moments(
    two_shock_order_2_unjittered_statespace,
):
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    values = _two_shock_exact_values()
    n_lags = 3
    _, dr_names, _, autocovariances = _two_shock_pruned_moments(n_lags=n_lags + 1)

    observed = [dr_names.index(name) for name in ["Y", "C"]]
    expected = autocovariances[:, observed][:, :, observed]
    expected[0] += np.diag([TWO_SHOCK_ERROR_SIGMAS["error_sigma_Y"], TWO_SHOCK_ERROR_SIGMAS["error_sigma_C"]]) ** 2
    standard_deviations = np.sqrt(np.diag(expected[0]))
    expected = expected / np.outer(standard_deviations, standard_deviations)

    posterior = xr.Dataset(
        {
            name: (("chain", "draw", *(ss_mod.param_dims.get(name) or ())), np.asarray(values[name])[None, None])
            for name in ss_mod.param_names
        },
        coords={"chain": [0], "draw": [0], **{dim: list(labels) for dim, labels in ss_mod.coords.items()}},
    )
    sampled = ss_mod.sample_autocorrelation_matrices(posterior, n_lags=n_lags, observed=True).isel(chain=0, draw=0)

    assert_allclose(sampled.values, expected, rtol=1e-6)


def test_second_order_observable_moments_are_those_of_the_pruned_moments(two_shock_order_2_unjittered_statespace):
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    values = _two_shock_exact_values()
    n_lags = 2
    _, dr_names, mean, autocovariances = _two_shock_pruned_moments(n_lags=n_lags + 1)

    observed = [dr_names.index(name) for name in ["Y", "C"]]
    autocovariances = autocovariances[:, observed][:, :, observed]
    autocovariances[0] += (
        np.diag([TWO_SHOCK_ERROR_SIGMAS["error_sigma_Y"], TWO_SHOCK_ERROR_SIGMAS["error_sigma_C"]]) ** 2
    )
    inputs = [ss_mod._name_to_variable[name] for name in ss_mod.param_names]
    moments, obs_intercept = pytensor.function(
        inputs, [ss_mod._observable_moments(n_lags=n_lags), ss_mod.ssm["obs_intercept"]], on_unused_input="ignore"
    )(*[values[name] for name in ss_mod.param_names])

    rows, columns = np.tril_indices(2)
    expected = np.concatenate(
        [obs_intercept + mean[observed], autocovariances[0][rows, columns], autocovariances[1:].ravel()]
    )
    assert_allclose(moments, expected, rtol=1e-6)


def _symmetric_perturbations(ss_mod, values, step):
    """Yield each Jacobian column's label with the parameter values moved by ``+step`` and ``-step`` along it."""
    shock_names = [shock.base_name for shock in ss_mod.shocks]
    for name in ss_mod.param_names:
        value = np.asarray(values[name], dtype=float)
        if value.ndim == 0:
            yield name, values | {name: value + step}, values | {name: value - step}
            continue
        for i, j in zip(*np.tril_indices(len(shock_names)), strict=True):
            direction = np.zeros_like(value)
            direction[i, j] = direction[j, i] = 1.0
            label = f"{name}[{shock_names[i]}, {shock_names[j]}]"
            yield label, values | {name: value + step * direction}, values | {name: value - step * direction}


@pytest.mark.parametrize("order", [1, 2], ids=["order_1", "order_2"])
def test_observable_moment_jacobian_matches_finite_differences(
    order, autocorrelation_setup, two_shock_order_2_unjittered_statespace
):
    if order == 1:
        ss_mod, posterior = autocorrelation_setup
        values = {name: float(posterior[name].isel(chain=0, draw=0)) for name in ss_mod.param_names}
    else:
        ss_mod = two_shock_order_2_unjittered_statespace
        ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
        values = _two_shock_exact_values()

    moments = ss_mod._observable_moments(n_lags=2)
    jacobian, labels = ss_mod._parameter_jacobian(moments)
    inputs = [ss_mod._name_to_variable[name] for name in ss_mod.param_names]
    moments_and_jacobian = pytensor.function(inputs, [moments, jacobian], on_unused_input="ignore")

    def evaluate(point):
        return moments_and_jacobian(*[point[name] for name in ss_mod.param_names])

    _, analytic = evaluate(values)
    step = 1e-7
    finite_difference = {
        label: (evaluate(up)[0] - evaluate(down)[0]) / (2 * step)
        for label, up, down in _symmetric_perturbations(ss_mod, values, step)
    }

    assert list(finite_difference) == labels
    assert_allclose(analytic, np.column_stack(list(finite_difference.values())), rtol=1e-4, atol=1e-7)


def _constant_draws(values, n_draws):
    return xr.Dataset(
        {name: (("chain", "draw"), np.full((1, n_draws), value)) for name, value in values.items()},
        coords={"chain": [0], "draw": np.arange(n_draws)},
    )


def test_identification_finds_parameters_that_enter_only_as_a_product():
    ss_mod = statespace_from_gcn(TEST_GCNS / "product_only_params.gcn", verbose=False)
    ss_mod.configure(observed_states=["x", "y"], verbose=False)
    draws = _constant_draws({"rho": 0.8, "sigma_epsilon_x": 0.01, "sigma_epsilon_y": 0.02}, n_draws=3)
    draws["alpha"] = ("chain", "draw"), [[0.5, 1.0, 2.0]]
    draws["gamma"] = ("chain", "draw"), [[1.5, 0.5, 0.25]]

    identification = ss_mod.sample_identification(draws, tests=["moments"], n_lags=2, tol=1e-6, normalize_rows=True)
    moments = identification["moments"].to_dataset()

    n_parameters = len(ss_mod.param_names)
    assert moments.attrs == {"tol": 1e-6, "normalize_rows": 1, "n_lags": 2}
    assert type(moments.attrs["normalize_rows"]) is int
    assert list(moments["parameter"].values) == list(ss_mod.param_names)
    assert moments["right_singular_vectors"].dims == ("chain", "draw", "singular_value", "parameter")
    assert moments["pairwise_cosine"].dims == ("chain", "draw", "parameter", "parameter_aux")
    assert_allclose(moments["jacobian_rank"].values, n_parameters - 1)

    null_direction = moments["right_singular_vectors"].isel(chain=0, singular_value=n_parameters - 1)
    expected = xr.zeros_like(null_direction)
    expected.loc[{"parameter": "alpha"}] = draws["alpha"].isel(chain=0)
    expected.loc[{"parameter": "gamma"}] = -draws["gamma"].isel(chain=0)
    expected = expected / np.sqrt((expected**2).sum("parameter"))
    sign = np.sign((null_direction * expected).sum("parameter"))
    assert_allclose((sign * null_direction).values, expected.values, atol=1e-8)
    assert_allclose(moments["pairwise_cosine"].sel(parameter="alpha", parameter_aux="gamma").values, 1.0)


def test_identification_of_an_rbc_observed_with_measurement_error_is_full_rank(rbc_statespace):
    observed = ["Y", "C", "I", "L"]
    rbc_statespace.configure(observed_states=observed, measurement_error=observed, verbose=False)
    calibration = load_and_cache_model("rbc_linearized.gcn").parameters()
    values = {name: float(calibration[name]) if name in calibration else 0.01 for name in rbc_statespace.param_names}

    moments = rbc_statespace.sample_identification(
        _constant_draws(values, n_draws=1), tests=["moments"], n_lags=2, tol=1e-6, normalize_rows=False
    )["moments"]

    assert_allclose(moments["jacobian_rank"].values, len(values))


@pytest.mark.parametrize(
    "tests, message",
    [([], "at least one identification test"), (["moments", "spectrum"], "Unknown identification tests")],
    ids=["empty", "unknown"],
)
def test_identification_rejects_invalid_tests(rbc_statespace, tests, message):
    rbc_statespace.configure(observed_states=["Y"], verbose=False)
    with pytest.raises(ValueError, match=message):
        rbc_statespace.sample_identification(xr.Dataset(), tests=tests, n_lags=2, tol=1e-6, normalize_rows=True)


def test_second_order_likelihood_of_a_linear_model_is_the_first_order_likelihood():
    """
    A linear model has no second-order terms, so its second-order state parts stay at zero.

    The covariance jitter is off because the filter adds it to every state, and the second-order model has more.
    """
    data = pd.DataFrame(
        np.random.default_rng(0).normal(scale=0.01, size=(50, 1)),
        columns=["Y"],
        index=pd.date_range("2000-01-01", periods=50, freq="QS"),
    )

    def logp(order):
        ss_mod = statespace_from_gcn(TEST_GCNS / "rbc_linearized.gcn", order=order, cov_jitter=0.0, verbose=False)
        ss_mod.configure(observed_states=["Y"], measurement_error=["Y"], constant_params="auto", verbose=False)
        with pm.Model(coords=ss_mod.coords) as m:
            ss_mod.to_pymc()
            pm.Gamma("sigma_epsilon_A", alpha=2, beta=100)
            pm.Gamma("error_sigma_Y", alpha=2, beta=100)
            ss_mod.build_statespace_graph(data, add_norm_check=False)
        return m.compile_logp()(m.initial_point())

    assert_allclose(logp(order=2), logp(order=1), rtol=1e-10)


LIKELIHOOD_REDUCTION_CASES = [
    pytest.param("rbc_linearized.gcn", 1, {"observed_states": ["Y"]}, id="selector"),
    pytest.param(
        "rbc_linearized.gcn",
        1,
        {"observed_states": ["Y"], "measurement_error": ["Y"], "solver": "cycle_reduction"},
        id="cycle_reduction",
    ),
    pytest.param(
        "rbc_linearized.gcn",
        1,
        {"observed_states": ["Y"], "measurement_error": ["Y"], "solver": "scan_cycle_reduction"},
        id="scan_cycle_reduction",
    ),
    pytest.param(
        "rbc_linearized.gcn",
        1,
        {
            "observed_states": ["Y"],
            "measurement_error": ["Y"],
            "temporal_aggregation": {"Y": "sum"},
            "aggregation_period": 4,
        },
        id="cumulator",
    ),
    pytest.param(
        NL_GCN,
        1,
        {
            "observed_states": ["dY"],
            "measurement_error": ["dY"],
            "observation_equations": {"dY": "log(Y[]) - log(Y[-1])"},
        },
        id="lagged_observation_equation",
    ),
    pytest.param(
        "one_block_1_ss_2shock.gcn",
        2,
        {"observed_states": ["Y", "C"], "measurement_error": ["Y", "C"]},
        id="second_order",
    ),
]


@pytest.mark.parametrize(("gcn_file", "order", "configuration"), LIKELIHOOD_REDUCTION_CASES)
def test_states_left_out_of_the_likelihood_feed_no_kept_state_or_observation(gcn_file, order, configuration):
    ss_mod = statespace_from_gcn(TEST_GCNS / gcn_file, order=order, verbose=False)
    ss_mod.configure(constant_params="auto", verbose=False, **configuration)

    keep = ss_mod._likelihood_state_positions
    drop = np.setdiff1d(np.arange(ss_mod.k_states), keep)
    param_values = load_and_cache_model(gcn_file).parameters()
    T, Z = _evaluate_at(ss_mod, [ss_mod.ssm["transition"], pt.as_tensor(ss_mod.ssm["design"])], param_values)

    assert drop.size > 0
    assert_allclose(T[np.ix_(keep, drop)], 0.0, atol=1e-12)
    assert_allclose(Z[:, drop], 0.0, atol=1e-12)


@pytest.mark.filterwarnings("ignore:Provided data contains missing values")
@pytest.mark.parametrize(("gcn_file", "order", "configuration"), LIKELIHOOD_REDUCTION_CASES)
def test_likelihood_over_the_observed_and_lagged_states_is_the_full_system_likelihood(gcn_file, order, configuration):
    ss_mod = statespace_from_gcn(TEST_GCNS / gcn_file, order=order, verbose=False)
    ss_mod.configure(constant_params="auto", verbose=False, **configuration)

    observed = configuration["observed_states"]
    data = pd.DataFrame(
        np.random.default_rng(0).normal(scale=0.01, size=(40, len(observed))),
        columns=observed,
        index=pd.date_range("2000-01-01", periods=40, freq="QS"),
    )
    data.iloc[[5, 17]] = np.nan

    def logp_and_gradient():
        with pm.Model(coords=ss_mod.coords) as m:
            ss_mod.to_pymc()
            for name in ss_mod.param_names:
                if name not in m.named_vars:
                    pm.Gamma(name, alpha=2, beta=100, dims=ss_mod.param_dims.get(name))
            ss_mod.build_statespace_graph(data, add_norm_check=False)
        return m.compile_fn([m.logp(), m.dlogp()])(m.initial_point())

    reduced_logp, reduced_gradient = logp_and_gradient()
    with mock.patch.object(DSGEStateSpace, "make_likelihood", PyMCStateSpace.make_likelihood):
        full_logp, full_gradient = logp_and_gradient()

    assert np.isfinite(reduced_logp)
    assert_allclose(reduced_logp, full_logp, rtol=1e-8)
    assert_allclose(reduced_gradient, full_gradient, rtol=1e-6, atol=1e-8)


def test_likelihood_filters_the_lagged_and_observed_states_and_outputs_cover_every_state(rbc_statespace):
    rbc_statespace.configure(observed_states=["Y"], constant_params="auto", verbose=False)
    data = pd.DataFrame(np.zeros((10, 1)), columns=["Y"], index=pd.date_range("2000-01-01", periods=10, freq="QS"))

    with pm.Model(coords=rbc_statespace.coords):
        rbc_statespace.to_pymc()
        rbc_statespace.build_statespace_graph(data, add_norm_check=False)
        filtered_states = rbc_statespace.make_filter_outputs(names="filtered_states")["filtered_states"]

    kept = np.array(rbc_statespace.state_names)[rbc_statespace._likelihood_state_positions]
    assert kept.tolist() == ["A", "K", "Y"]
    assert filtered_states.type.shape[-1] == rbc_statespace.k_states


def test_loglikelihood_burn_leaves_the_first_periods_unscored(rbc_statespace):
    rbc_statespace.configure(observed_states=["Y"], constant_params="auto", verbose=False)
    data = pd.DataFrame(
        np.random.default_rng(0).normal(scale=0.01, size=(40, 1)),
        columns=["Y"],
        index=pd.date_range("2000-01-01", periods=40, freq="QS"),
    )

    def likelihood_and_terms(loglikelihood_burn):
        with pm.Model(coords=rbc_statespace.coords) as m:
            rbc_statespace.to_pymc()
            for name in rbc_statespace.param_names:
                if name not in m.named_vars:
                    pm.Gamma(name, alpha=2, beta=100, dims=rbc_statespace.param_dims.get(name))
            rbc_statespace.build_statespace_graph(data, add_norm_check=False, loglikelihood_burn=loglikelihood_burn)
        likelihood = m["obs"]
        [terms] = m.replace_rvs_by_values([likelihood.owner.inputs[2]])
        return m.compile_fn([m.logp(vars=[likelihood]), terms])(m.initial_point())

    full_logp, full_terms = likelihood_and_terms(0)
    burned_logp, burned_terms = likelihood_and_terms(10)

    assert_allclose(burned_logp, full_logp - full_terms[:10].sum(), rtol=1e-10)
    assert_allclose(burned_terms[:10], 0.0)
    assert_allclose(burned_terms[10:], full_terms[10:], rtol=1e-12)


@pytest.mark.parametrize("loglikelihood_burn", [-1, 10])
def test_loglikelihood_burn_must_leave_periods_to_score(rbc_statespace, loglikelihood_burn):
    rbc_statespace.configure(observed_states=["Y"], constant_params="auto", verbose=False)
    data = pd.DataFrame(np.zeros((10, 1)), columns=["Y"], index=pd.date_range("2000-01-01", periods=10, freq="QS"))

    with pm.Model(coords=rbc_statespace.coords), pytest.raises(ValueError, match="loglikelihood_burn"):
        rbc_statespace.to_pymc()
        rbc_statespace.build_statespace_graph(data, add_norm_check=False, loglikelihood_burn=loglikelihood_burn)


@pytest.mark.parametrize(
    ("kwargs", "exception", "match"),
    [
        ({"observed_states": ["Y"], "temporal_aggregation": {"Y": "sum"}}, NotImplementedError, "Temporal aggregation"),
        (
            {"observed_states": ["Y_growth"], "observation_equations": {"Y_growth": "log(Y[]) - log(Y[-1])"}},
            NotImplementedError,
            "lagged variable",
        ),
        ({"observed_states": ["Y", "C", "I"]}, ValueError, "only 2 sources of stochastic variation"),
    ],
    ids=["temporal_aggregation", "lagged_observation_equation", "more_series_than_shocks"],
)
def test_second_order_configure_rejects_unsupported_setups_and_keeps_the_last_configuration(
    two_shock_order_2_statespace, kwargs, exception, match
):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["C"], measurement_error=["C"], verbose=False)
    configuration = (ss_mod.observed_states, ss_mod.param_names, ss_mod.k_states)

    with pytest.raises(exception, match=match):
        ss_mod.configure(verbose=False, **kwargs)

    assert (ss_mod.observed_states, ss_mod.param_names, ss_mod.k_states) == configuration


def _two_shock_draws(ss_mod, n_draws, group):
    """Inference data holding ``n_draws`` copies of the GCN parameters and the exact shocks, fit to zero data."""
    values = _two_shock_exact_values()
    draws = xr.Dataset(
        {
            name: (
                ("chain", "draw", *(ss_mod.param_dims.get(name) or ())),
                np.repeat(np.asarray(values[name])[None, None], n_draws, axis=1),
            )
            for name in ss_mod.param_names
        },
        coords={
            "chain": [0],
            "draw": np.arange(n_draws),
            **{dim: list(labels) for dim, labels in ss_mod.coords.items()},
        },
    )
    observed = xr.Dataset(
        {"obs": (("time", "observed_state"), np.zeros((10, 2)))},
        coords={"time": pd.date_range("2000-01-01", periods=10, freq="QS"), "observed_state": ["Y", "C"]},
    )
    return xr.DataTree.from_dict(
        {group: draws, "observed_data": observed, "constant_data": observed.rename({"obs": "data"})}
    )


IRF_STEPS = 8
TWO_SHOCK_TRAJECTORY = np.zeros((IRF_STEPS, 2))
TWO_SHOCK_TRAJECTORY[[0, 3]] = [[0.01, 0.0], [0.0, -0.02]]
REORDERED_SHOCK_COV = np.array([[9e-4, -3e-5], [-3e-5, 1e-4]])


@pytest.mark.parametrize(
    ("irf_kwargs", "impulse_paths"),
    [
        (
            {"shock_size": np.array([0.01, -0.02])},
            np.eye(IRF_STEPS, 1)[None] * [0.01, -0.02],
        ),
        ({"orthogonalize_shocks": True}, np.eye(IRF_STEPS, 1)[None] * np.linalg.cholesky(TWO_SHOCK_COV).T[:, None]),
        ({"shock_trajectory": TWO_SHOCK_TRAJECTORY}, TWO_SHOCK_TRAJECTORY[None]),
        (
            {"orthogonalize_shocks": True, "shock_order": ["epsilon_B", ...], "shock_cov": REORDERED_SHOCK_COV},
            np.eye(IRF_STEPS, 1)[None] * np.linalg.cholesky(REORDERED_SHOCK_COV[::-1, ::-1])[::-1].T[:, None],
        ),
    ],
    ids=["shock_size", "orthogonalized", "shock_trajectory", "reordered"],
)
def test_second_order_impulse_responses_are_pruned_paths_from_the_steady_state(
    two_shock_order_2_unjittered_statespace, irf_kwargs, impulse_paths
):
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    idata = _two_shock_draws(ss_mod, n_draws=1, group="posterior")

    responses = ss_mod.impulse_response_function(idata, n_steps=IRF_STEPS, progressbar=False, **irf_kwargs)["irf"]

    solution = load_and_cache_model("one_block_1_ss_2shock.gcn").solve_model(order=2, verbose=False)
    expected = compile_pruned_second_order_path()(
        ghx=solution.ghx,
        ghu=solution.ghu,
        ghxx=solution.ghxx,
        ghxu=solution.ghxu,
        ghuu=solution.ghuu,
        ghs2=np.zeros(len(solution.variable_names)),
        shocks=impulse_paths,
        state_positions=solution.dr_order.lag_positions,
    )[..., solution.dr_order.inv_var_order]
    if "orthogonalize_shocks" not in irf_kwargs:
        expected = expected[0]
    assert_allclose(responses.isel(chain=0, draw=0).values, expected, atol=1e-12)

    levels = ss_mod.deviations_to_levels(responses, idata).isel(chain=0, draw=0)
    assert_allclose(levels.sel(variable=solution.variable_names).values, solution.to_levels(expected))


def test_second_order_impulse_responses_need_an_impulse(two_shock_order_2_statespace):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["Y"], measurement_error=["Y"], verbose=False)

    with pytest.raises(ValueError, match="no impulse to apply"):
        ss_mod.impulse_response_function(None, use_posterior_cov=False)


@pytest.mark.parametrize("group", ["prior", "posterior"])
def test_second_order_unconditional_trajectories_are_pruned_paths_of_their_shocks(
    two_shock_order_2_unjittered_statespace, group
):
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    idata = _two_shock_draws(ss_mod, n_draws=3, group=group)
    sample = getattr(ss_mod, f"sample_unconditional_{group}")

    trajectories = sample(idata, random_seed=0, progressbar=False).to_dataset()
    latent = trajectories[f"{group}_latent"].isel(chain=0)
    shocks = trajectories[f"{group}_shocks"].isel(chain=0).values

    solution = load_and_cache_model("one_block_1_ss_2shock.gcn").solve_model(order=2, verbose=False)
    expected = compile_pruned_second_order_path()(
        ghx=solution.ghx,
        ghu=solution.ghu,
        ghxx=solution.ghxx,
        ghxu=solution.ghxu,
        ghuu=solution.ghuu,
        ghs2=solution.ghs2(TWO_SHOCK_COV),
        shocks=shocks[:, 1:],
        state_positions=solution.dr_order.lag_positions,
    )[..., solution.dr_order.inv_var_order]

    assert np.abs(shocks[:, 1:]).min() > 0
    assert_allclose(shocks[:, 0], 0)
    assert_allclose(latent.isel(time=0).values, 0)
    assert_allclose(latent.isel(time=slice(1, None)).sel(variable=solution.variable_names).values, expected, atol=1e-12)
    np.testing.assert_array_equal(latent["time"].values, idata.observed_data["time"].values)

    levels = ss_mod.deviations_to_levels(trajectories, idata, group=group)[f"{group}_latent"]
    final_draw = {"chain": 0, "draw": 0, "time": -1}
    deviation = trajectories[f"{group}_latent"].isel(final_draw).sel(variable=solution.variable_names).values
    assert_allclose(levels.isel(final_draw).sel(variable=solution.variable_names), solution.to_levels(deviation))


FORECAST_PERIODS = 5


def test_second_order_forecasts_are_pruned_paths_from_their_initial_state(two_shock_order_2_unjittered_statespace):
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION | {"measurement_error": None})
    solution = load_and_cache_model("one_block_1_ss_2shock.gcn").solve_model(order=2, verbose=False)
    n_states = len(solution.dr_order.lag_positions)

    # Forecasting takes the initial state and the shocks from the draws, which pins the paths exactly.
    rng = np.random.default_rng(0)
    initial_state = rng.normal(scale=0.01, size=2 * n_states)
    shocks = rng.normal(scale=0.01, size=(FORECAST_PERIODS, 2))
    idata = _two_shock_draws(ss_mod, n_draws=1, group="posterior")
    idata["posterior"] = idata.posterior.to_dataset().assign(
        forecast_initial_state=(("chain", "draw", "part"), initial_state[None, None]),
        forecast_shocks=(("chain", "draw", "period", "shock_name"), shocks[None, None]),
    )

    forecasts = ss_mod.forecast(idata, periods=FORECAST_PERIODS, verbose=False, random_seed=0, progressbar=False)
    latent = forecasts["forecast_latent"].isel(chain=0, draw=0)
    observed = forecasts["forecast_observed"].isel(chain=0, draw=0)

    expected = pruned_second_order_path(
        ghx=solution.ghx,
        ghu=solution.ghu,
        ghxx=solution.ghxx,
        ghxu=solution.ghxu,
        ghuu=solution.ghuu,
        ghs2=solution.ghs2(TWO_SHOCK_COV),
        shocks=shocks,
        state_positions=solution.dr_order.lag_positions,
        initial_first_order_states=initial_state[:n_states],
        initial_second_order_states=initial_state[n_states:],
    ).eval()[..., solution.dr_order.inv_var_order]
    assert_allclose(latent.sel(variable=solution.variable_names).values, expected, atol=1e-12)

    last_date = idata.observed_data["time"].values[-1]
    expected_dates = pd.date_range(last_date, periods=FORECAST_PERIODS + 1, freq="QS")[1:]
    np.testing.assert_array_equal(latent["time"].values, expected_dates.values)

    y_steady_state = solution.steady_state[solution.variable_names.index("Y")]
    y_intercept = _steady_state_intercept(pt.as_tensor(y_steady_state), ss_mod.log_linear_treatment["Y"]).eval()
    assert_allclose(observed.sel(observed_state="Y"), latent.sel(variable="Y") + y_intercept, atol=1e-12)
    assert_allclose(observed.sel(observed_state="C"), latent.sel(variable="C"), atol=1e-12)


def test_second_order_forecasts_start_from_the_filter_output_at_the_start_date(two_shock_order_2_unjittered_statespace):
    ss_mod = two_shock_order_2_unjittered_statespace
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    idata = _two_shock_draws(ss_mod, n_draws=1, group="posterior")
    data = np.random.default_rng(0).normal(scale=0.01, size=idata.constant_data["data"].shape)
    idata["constant_data"] = idata.constant_data.to_dataset().assign(data=idata.constant_data["data"].copy(data=data))

    time_index = ss_mod._get_fit_time_index(idata)
    t0, forecast_index = ss_mod._build_forecast_index(time_index=time_index, start=time_index[4], periods=2)
    hook_arguments = {
        "idata": idata,
        "group": "posterior",
        "time_index": time_index,
        "t0": t0,
        "forecast_index": forecast_index,
        "scenario": None,
        "filter_output": "filtered",
        "mvn_method": "svd",
    }

    def sample(model, name):
        return pm.sample_posterior_predictive(idata.posterior, var_names=[name], model=model, progressbar=False)[
            "posterior_predictive"
        ][name]

    initial_mean = sample(ss_mod._build_forecast_model(**hook_arguments), "forecast_initial_state_mean")
    full_state_mean = sample(PyMCStateSpace._build_forecast_model(ss_mod, **hook_arguments), "x0_slice")

    parts = [f"{name}_{part}" for part in ("first_order", "second_order") for name in ss_mod._lagged_state_names]
    states = list(ss_mod.coords[ALL_STATE_DIM])
    assert_allclose(initial_mean.values, full_state_mean.values[..., [states.index(name) for name in parts]])


def test_second_order_forecasts_refuse_scenarios(two_shock_order_2_statespace):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["Y"], measurement_error=["Y"], verbose=False)

    with pytest.raises(NotImplementedError, match="Scenario forecasts are not supported at order 2"):
        ss_mod._build_forecast_model(
            idata=None,
            group="posterior",
            time_index=None,
            t0=None,
            forecast_index=None,
            scenario={},
            filter_output="smoothed",
            mvn_method="svd",
        )


def test_first_order_forecasts_follow_the_start_date():
    ss_mod = statespace_from_gcn(TEST_GCNS / "one_block_1_ss_2shock.gcn", verbose=False)
    ss_mod.configure(**TWO_SHOCK_EXACT_CONFIGURATION)
    idata = _two_shock_draws(ss_mod, n_draws=2, group="posterior")

    forecasts = ss_mod.forecast(idata, periods=FORECAST_PERIODS, verbose=False, random_seed=0, progressbar=False)
    latent = forecasts["forecast_latent"]

    assert latent.dims == ("chain", "draw", "time", ALL_STATE_DIM)
    last_date = idata.observed_data["time"].values[-1]
    expected_dates = pd.date_range(last_date, periods=FORECAST_PERIODS + 1, freq="QS")[1:]
    np.testing.assert_array_equal(latent["time"].values, expected_dates.values)
    assert np.isfinite(latent.values).all()


def test_second_order_levels_refuse_filtered_states(two_shock_order_2_statespace):
    """Filtered and smoothed states at order 2 are parts of the pruned state, which have no level of their own."""
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["Y"], measurement_error=["Y"], verbose=False)
    calibration = dict(load_and_cache_model("one_block_1_ss_2shock.gcn").parameters()) | {
        "sigma_epsilon_A": 0.01,
        "sigma_epsilon_B": 0.02,
        "error_sigma_Y": 0.01,
    }
    draws = xr.Dataset(
        {name: (("chain", "draw"), [[calibration[name]]]) for name in ss_mod.param_names},
        coords={"chain": [0], "draw": [0]},
    )
    states = list(ss_mod.coords[ALL_STATE_DIM])
    smoothed = xr.DataArray(
        np.zeros((1, 1, 3, len(states))),
        dims=("chain", "draw", "time", ALL_STATE_DIM),
        coords={"chain": [0], "draw": [0], ALL_STATE_DIM: states},
    )

    with pytest.raises(NotImplementedError, match="Filtered and smoothed states"):
        ss_mod.deviations_to_levels(smoothed, draws)


@pytest.mark.filterwarnings("ignore:Provided data contains missing values and will be automatically imputed")
def test_second_order_data_from_prior_keeps_the_requested_index(two_shock_order_2_statespace):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["Y", "C"], measurement_error=["Y", "C"], constant_params="auto", verbose=False)
    with pm.Model(coords=ss_mod.coords) as pm_mod:
        ss_mod.to_pymc()
        for name in ["sigma_epsilon_A", "sigma_epsilon_B", "error_sigma_Y", "error_sigma_C"]:
            pm.Gamma(name, alpha=2, beta=100)

    index = pd.date_range("1990-01-01", periods=12, freq="QS")
    _, data, _ = data_from_prior(statespace_mod=ss_mod, pymc_model=pm_mod, index=index, n_samples=3, random_seed=0)

    assert list(data.columns) == ["Y", "C"]
    assert data.index.equals(index)
    assert data.notna().all().all()


def test_second_order_full_shock_covariance_is_over_the_structural_shocks(two_shock_order_2_statespace):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(observed_states=["Y"], measurement_error=["Y"], full_shock_covariance=True, verbose=False)

    assert ss_mod.param_info["state_cov"]["shape"] == (2, 2)
    assert ss_mod.param_dims["state_cov"] == ("structural_shock", "structural_shock_aux")
    assert ss_mod.coords["structural_shock"] == ("epsilon_A", "epsilon_B")
    assert ss_mod.shock_names[:3] == ("epsilon_A", "epsilon_B", "epsilon_A * epsilon_A")


def test_second_order_statespace_observes_variables_not_their_parts(two_shock_order_2_statespace):
    with pytest.raises(ValueError, match="unknown to the model"):
        two_shock_order_2_statespace.configure(observed_states=["Y_first_order"], verbose=False)


def test_second_order_observation_equation_loads_both_parts_of_a_variable(two_shock_order_2_statespace):
    ss_mod = two_shock_order_2_statespace
    ss_mod.configure(
        observed_states=["log_output"],
        measurement_error=["log_output"],
        observation_equations={"log_output": "log(Y[])"},
        verbose=False,
    )
    (design,) = _evaluate_with_shocks_at(ss_mod, [ss_mod.ssm["design"]])

    first_order = ss_mod.state_names.index("Y_first_order")
    second_order = ss_mod.state_names.index("Y_second_order")
    assert np.flatnonzero(design[0]).tolist() == [first_order, second_order]
    assert design[0, first_order] == design[0, second_order]


def test_statespace_order_must_be_one_or_two():
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        statespace_from_gcn(TEST_GCNS / "rbc_linearized.gcn", order=3, verbose=False)


def test_every_test_sharing_a_statespace_configures_it_first():
    """
    The module-scoped statespace fixtures are shared, and ``configure`` fully overwrites what came before.

    That is only safe while every test configures before it reads. One that reads without configuring would
    silently inherit whatever the previous test set up, which is why this is checked rather than commented.
    """
    shared_fixtures = {
        "rbc_statespace",
        "rbc_nonlinear_ss",
        "open_rbc_statespace",
        "two_shock_order_2_statespace",
        "two_shock_order_2_unjittered_statespace",
    }
    source = Path(__file__).read_text()
    blocks = re.split(r"\n(?=def |@pytest)", source)

    checked = []
    for block in blocks:
        signature = re.search(r"def (test_\w+)\(([^)]*)\)", block, re.S)
        if signature is None:
            continue
        name, arguments = signature.groups()
        if not shared_fixtures & set(re.findall(r"\w+", arguments)):
            continue
        checked.append(name)
        assert ".configure(" in block, f"{name} reads a shared statespace without configuring it first"

    assert len(checked) > 15, "the shared fixtures lost their consumers; this guard is no longer watching anything"
