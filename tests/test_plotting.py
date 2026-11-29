import warnings

from types import SimpleNamespace

import arviz_base as azb
import arviz_stats as azs
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import preliz as pz
import pymc as pm
import pytest
import xarray as xr

from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colorbar import Colorbar
from matplotlib.image import AxesImage
from matplotlib.ticker import StrMethodFormatter

import gEconpy.plotting

from gEconpy.model.simulate import impulse_response_function, simulate
from gEconpy.model.statespace import DSGEStateSpace
from gEconpy.model.statistics import (
    autocorrelation_matrix,
    check_bk_condition,
    eigenvalue_sensitivity,
    stationary_covariance_matrix,
)
from gEconpy.plotting import (
    annotate_heatmap,
    plot_acf,
    plot_corner,
    plot_covariance_matrix,
    plot_eigenvalue_sensitivity,
    plot_eigenvalues,
    plot_estimated_matrix,
    plot_heatmap,
    plot_irf,
    plot_kalman_filter,
    plot_posterior_with_prior,
    plot_priors,
    plot_simulation,
    plot_solvability,
    plot_solvability_summary,
    plot_timeseries,
    prepare_gridspec_figure,
    set_axis_cmap,
)
from tests._resources.cache_compiled_models import (
    load_and_cache_model,
    load_and_cache_statespace,
)

# MPLBACKEND=Agg is set under [tool.pytest.ini_options] in pyproject.toml, so every figure renders off-screen.
SS_KW = {"progressbar": False, "verbose": False}
LINEARIZE_KW = {"verbose": False, "steady_state_kwargs": SS_KW}


@pytest.fixture(autouse=True)
def _close_figures():
    """Close any figures a test leaves open so they do not accumulate."""
    yield
    plt.close("all")


# Each fixture builds a plotting input once per session, so the tests below sweep argument combinations through
# them without recompiling models.
@pytest.fixture(scope="session")
def rbc_model():
    return load_and_cache_model("rbc_linearized.gcn")


@pytest.fixture(scope="session")
def one_block_model():
    return load_and_cache_model("one_block_1.gcn")


@pytest.fixture(scope="session")
def simulation_data(rbc_model):
    # No test below reads a simulated value: they count panels, lines and bands, and the one checking
    # trajectory count reads it off this array. The path count only has to be enough to draw a band.
    return simulate(
        rbc_model,
        simulation_length=100,
        n_simulations=50,
        shock_std=0.1,
        solver="gensys",
        verbose=False,
        steady_state_kwargs=SS_KW,
    )


@pytest.fixture(scope="session")
def irf_setup():
    model = load_and_cache_model("full_nk.gcn")
    model.steady_state(verbose=False)
    solution = model.solve_model(return_matrices=False, verbose=False, solver="gensys")
    irf = impulse_response_function(
        model,
        solution=solution,
        simulation_length=100,
        shock_size=0.1,
        return_individual_shocks=True,
    )
    return model, irf


@pytest.fixture(scope="session")
def cov_matrix(one_block_model):
    return stationary_covariance_matrix(
        one_block_model,
        shock_cov_matrix=np.eye(1) * 0.01,
        return_df=True,
        verbose=False,
        steady_state_kwargs=SS_KW,
    )


@pytest.fixture(scope="session")
def acf_data(one_block_model):
    return autocorrelation_matrix(
        one_block_model,
        shock_cov_matrix=np.eye(1) * 0.01,
        return_xr=True,
        verbose=False,
        steady_state_kwargs=SS_KW,
    )


@pytest.fixture(scope="session")
def posterior_acf():
    """Synthetic posterior autocorrelation tensor (chain, draw, lag, variable, variable_aux)."""
    rng = np.random.default_rng(0)
    variables, n_lags = ["Y", "C", "K"], 6
    values = np.zeros((4, 50, n_lags + 1, 3, 3))
    for i in range(3):
        rho = 0.8 + 0.05 * rng.standard_normal((4, 50, 1))
        values[:, :, :, i, i] = rho ** np.arange(n_lags + 1)
    return xr.DataArray(
        values,
        dims=["chain", "draw", "lag", "variable", "variable_aux"],
        coords={"lag": np.arange(n_lags + 1), "variable": variables, "variable_aux": variables},
    )


@pytest.fixture(scope="session")
def reference_acf():
    """Synthetic point-estimate ACF (lag, variable) to overlay as a reference series."""
    variables, n_lags = ["Y", "C", "K"], 6
    values = np.stack([0.75 ** np.arange(n_lags + 1) for _ in variables], axis=1)
    return xr.DataArray(
        values,
        dims=["lag", "variable"],
        coords={"lag": np.arange(n_lags + 1), "variable": variables},
    )


@pytest.fixture(scope="session")
def sensitivity_data(one_block_model):
    # eigenvalue_sensitivity forwards its own verbose into model.steady_state, so it must not also appear in
    # steady_state_kwargs.
    return eigenvalue_sensitivity(one_block_model, verbose=False, steady_state_kwargs={"progressbar": False})


@pytest.fixture(scope="session")
def timeseries_data():
    """Build a plain DataFrame of time series with a datetime index."""
    rng = np.random.default_rng(0)
    index = pd.date_range("1950-01-01", periods=160, freq="QS")
    return pd.DataFrame(
        {name: rng.standard_normal(160).cumsum() for name in ("Y", "C", "K")},
        index=index,
    )


@pytest.fixture(scope="session")
def solvability_data():
    """Build a synthetic solvability table: parameter draws plus a ``failure_step`` column."""
    rng = np.random.default_rng(0)
    n = 120
    steps = np.array(
        [None, "steady_state", "perturbation", "blanchard-kahn", "deterministic_norm", "stochastic_norm"],
        dtype=object,
    )
    return pd.DataFrame(
        {
            "alpha": rng.uniform(0.2, 0.5, n),
            "beta": rng.uniform(0.90, 0.99, n),
            "rho": rng.uniform(0.50, 0.95, n),
            "failure_step": rng.choice(steps, size=n, p=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]),
        }
    )


@pytest.fixture(scope="session")
def fake_posterior_idata():
    """Posterior DataTree with three scalar parameters and a shock matrix, built from random arrays."""
    rng = np.random.default_rng(1234)
    n_chains, n_draws, k = 2, 200, 3
    posterior = {
        "alpha": rng.beta(2.0, 5.0, size=(n_chains, n_draws)),
        "beta": rng.normal(0.0, 1.0, size=(n_chains, n_draws)),
        "sigma": rng.gamma(2.0, 0.5, size=(n_chains, n_draws)),
        "state_chol_corr": rng.uniform(-1.0, 1.0, size=(n_chains, n_draws, k, k)),
    }
    return azb.from_dict(
        {"posterior": posterior},
        dims={"state_chol_corr": ["shock_dim_0", "shock_dim_1"]},
    )


@pytest.fixture(scope="session")
def ss_mod() -> DSGEStateSpace:
    model = load_and_cache_statespace("rbc_linearized.gcn")
    model.configure(
        observed_states=["Y", "C", "L"],
        measurement_error=["Y", "C", "L"],
        full_shock_covariance=False,
        solver="gensys",
        mode="FAST_RUN",
        verbose=False,
    )
    return model


@pytest.fixture(scope="session")
def pm_mod(ss_mod) -> pm.Model:
    with pm.Model(coords=ss_mod.coords) as pm_mod:
        ss_mod.to_pymc()

        for var_name in ss_mod.observed_states:
            pm.Gamma(f"error_sigma_{var_name}", alpha=2, beta=100)

        with warnings.catch_warnings(action="ignore"):
            ss_mod.build_statespace_graph(np.full((100, 3), np.nan))

    return pm_mod


@pytest.fixture(scope="session")
def prior_idata(pm_mod, ss_mod) -> tuple[xr.DataTree, pd.DataFrame]:
    with warnings.catch_warnings(action="ignore"):
        with pm_mod:
            prior = pm.sample_prior_predictive(25)

        unconditional_prior = ss_mod.sample_unconditional_prior(prior, progressbar=False)

        prior["unconditional_prior"] = unconditional_prior
        fake_data = (
            unconditional_prior["prior_observed"]
            .sel(observed_state=["Y", "C", "L"], chain=0, draw=0)
            .to_dataframe()["prior_observed"]
            .unstack("observed_state")
        )
        fake_data.index = pd.RangeIndex(0, 100)

        with pm_mod:
            ss_mod.build_statespace_graph(fake_data)

        observed_states = list(prior.constant_data.observed_state.values)
        prior["constant_data"] = prior.constant_data.to_dataset().assign(
            data=(("time", "observed_state"), fake_data[observed_states].values)
        )

        conditional_prior = ss_mod.sample_conditional_prior(prior, progressbar=False)
        prior["conditional_prior"] = conditional_prior

    return prior, fake_data


@pytest.mark.parametrize(
    "n_cols, n_plots",
    [(3, 9), (2, 9), (4, 9), (1, 5), (5, 3)],
    ids=["square", "tall", "wide", "single-col", "single-row"],
)
def test_prepare_gridspec_figure_count(n_cols, n_plots):
    _gs, locs = prepare_gridspec_figure(n_cols=n_cols, n_plots=n_plots)
    assert len(locs) == n_plots


def test_prepare_gridspec_figure_tall_last_loc():
    _gs, locs = prepare_gridspec_figure(n_cols=2, n_plots=9)
    assert locs[-1] == (slice(8, 10, None), slice(1, 3, None))


def test_prepare_gridspec_figure_wide_last_loc():
    _gs, locs = prepare_gridspec_figure(n_cols=4, n_plots=9)
    assert locs[-1] == (slice(4, 6, None), slice(3, 5, None))


@pytest.mark.parametrize(
    "kwargs, expected_titles",
    [
        ({}, ["Y", "C", "K"]),
        ({"vars_to_plot": ["K", "Y"]}, ["K", "Y"]),
        ({"n_cols": 1, "fig_kwargs": {"figsize": (8, 6), "dpi": 80}, "color": "tab:green"}, ["Y", "C", "K"]),
    ],
    ids=["defaults", "subset", "fig_and_line_kwargs"],
)
def test_plot_timeseries_one_panel_per_variable(timeseries_data, kwargs, expected_titles):
    fig = plot_timeseries(timeseries_data, **kwargs)
    assert [ax.get_title() for ax in fig.axes] == expected_titles
    assert all(len(ax.get_lines()) == 1 for ax in fig.axes)


def test_plot_timeseries_forwards_line_kwargs(timeseries_data):
    fig = plot_timeseries(timeseries_data, color="tab:green", lw=2.5)
    assert all(ax.get_lines()[0].get_color() == "tab:green" for ax in fig.axes)
    assert all(ax.get_lines()[0].get_linewidth() == 2.5 for ax in fig.axes)


@pytest.mark.parametrize(
    "kwargs, expected_titles",
    [
        ({"vars_to_plot": ["Y", "C", "K"]}, ["Y", "C", "K"]),
        ({"vars_to_plot": ["C", "Y"]}, ["C", "Y"]),
        ({"vars_to_plot": ["Y", "C", "K"], "ci": 0.95, "n_cols": 2}, ["Y", "C", "K"]),
        ({"vars_to_plot": ["Y", "C"], "cmap": "YlGn", "fill_color": "tab:red"}, ["Y", "C"]),
    ],
    ids=["three_vars", "two_vars_reordered", "ci_ncols", "cmap_fill"],
)
def test_plot_simulation_one_panel_per_variable(simulation_data, kwargs, expected_titles):
    fig = plot_simulation(simulation_data, **kwargs)
    assert [ax.get_title() for ax in fig.axes] == expected_titles


def test_plot_simulation_defaults_plots_all_variables(simulation_data, rbc_model):
    fig = plot_simulation(simulation_data)
    assert [ax.get_title() for ax in fig.axes] == [v.base_name for v in rbc_model.variables]


def test_plot_simulation_without_ci_draws_every_trajectory(simulation_data):
    fig = plot_simulation(simulation_data, vars_to_plot=["Y"])
    axis = fig.axes[0]
    assert len(axis.get_lines()) == simulation_data.sizes["simulation"]
    assert axis.findobj(PolyCollection) == []


def test_plot_simulation_with_ci_draws_mean_quantiles_and_band(simulation_data):
    fig = plot_simulation(simulation_data, vars_to_plot=["Y"], ci=0.9, fill_color="tab:red")
    axis = fig.axes[0]
    band = axis.findobj(PolyCollection)

    # One mean line plus the two quantile lines that edge the band.
    assert len(axis.get_lines()) == 3
    assert len(band) == 1
    assert np.allclose(band[0].get_facecolor()[0], mcolors.to_rgba("tab:red", alpha=0.25))


def test_plot_simulation_bad_var_raises(simulation_data):
    with pytest.raises(ValueError, match="Invalid not found among model variables"):
        plot_simulation(simulation_data, vars_to_plot=["Y", "C", "Invalid"])


def test_plot_irf_axis_and_line_counts(irf_setup):
    model, irf = irf_setup
    fig = plot_irf(irf, legend=True)
    assert len(fig.axes) == len(model.variables)
    assert len(fig.axes[0].get_lines()) == len(model.shocks)


@pytest.mark.parametrize("units", ["deviation", "level"])
def test_plot_irf_draws_the_requested_units(irf_setup, units):
    _model, irf = irf_setup
    fig = plot_irf(irf, vars_to_plot="Y", shocks_to_plot="epsilon_Y", units=units)

    np.testing.assert_allclose(
        fig.axes[0].get_lines()[0].get_ydata(), irf[units].sel(variable="Y", shock="epsilon_Y").values
    )


@pytest.mark.parametrize(
    ("as_input", "units", "match"),
    [
        (lambda irf: irf, "levels", "must be"),
        (lambda irf: irf["deviation"], "level", "but a DataArray was passed"),
    ],
    ids=["unknown_units", "levels_of_a_data_array"],
)
def test_plot_irf_rejects_units_it_cannot_plot(irf_setup, as_input, units, match):
    _model, irf = irf_setup
    with pytest.raises(ValueError, match=match):
        plot_irf(as_input(irf), units=units)


@pytest.mark.parametrize("shocks_to_plot", ["epsilon_Y", ["epsilon_Y"]], ids=["str", "list"])
def test_plot_irf_one_shock_line_count(irf_setup, shocks_to_plot):
    model, irf = irf_setup
    fig = plot_irf(irf, shocks_to_plot=shocks_to_plot)
    assert len(fig.axes) == len(model.variables)
    assert len(fig.axes[0].get_lines()) == 1


def test_plot_irf_one_variable_axis_count(irf_setup):
    model, irf = irf_setup
    fig = plot_irf(irf, vars_to_plot="Y")
    assert len(fig.axes) == 1
    assert len(fig.axes[0].get_lines()) == len(model.shocks)


def test_plot_irf_grid_and_cmap(irf_setup):
    _model, irf = irf_setup
    fig = plot_irf(irf, vars_to_plot=["Y", "C"], n_cols=1, cmap="viridis")
    assert len(fig.axes) == 2


def test_plot_irf_multiple_scenarios_list(irf_setup):
    model, irf = irf_setup
    fig = plot_irf([irf, irf], vars_to_plot=["Y", "C"])
    assert len(fig.axes) == 2
    # Both scenarios draw every shock on each panel, so lines double.
    assert len(fig.axes[0].get_lines()) == 2 * len(model.shocks)


def test_plot_irf_multiple_scenarios_dict(irf_setup):
    model, irf = irf_setup
    fig = plot_irf({"baseline": irf, "alternative": irf}, vars_to_plot=["Y"], legend=True)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].get_lines()) == 2 * len(model.shocks)


@pytest.mark.parametrize(
    ("color_by", "n_colors", "n_line_styles"),
    [("shock", 1, 2), ("scenario", 2, 1)],
    ids=["color_by_shock", "color_by_scenario"],
)
def test_plot_irf_color_by_names_the_dimension_that_color_distinguishes(irf_setup, color_by, n_colors, n_line_styles):
    _model, irf = irf_setup
    fig = plot_irf(
        {"baseline": irf, "alternative": irf}, vars_to_plot="Y", shocks_to_plot="epsilon_Y", color_by=color_by
    )
    lines = fig.axes[0].get_lines()

    assert len({mcolors.to_hex(line.get_color()) for line in lines}) == n_colors
    assert len({line.get_linestyle() for line in lines}) == n_line_styles


def test_plot_irf_color_by_scenario_legends_shocks_by_line_style(irf_setup):
    model, irf = irf_setup
    shock_names = [shock.base_name for shock in model.shocks][:2]
    fig = plot_irf(
        {"baseline": irf, "alternative": irf},
        vars_to_plot="Y",
        shocks_to_plot=shock_names,
        color_by="scenario",
        legend=True,
    )
    shock_legend = fig.legends[0]
    scenario_legend = fig.axes[0].get_legend()

    assert [text.get_text() for text in shock_legend.get_texts()] == shock_names
    assert len({handle.get_linestyle() for handle in shock_legend.legend_handles}) == len(shock_names)
    assert [text.get_text() for text in scenario_legend.get_texts()] == ["baseline", "alternative"]
    assert len({mcolors.to_hex(handle.get_color()) for handle in scenario_legend.legend_handles}) == 2


def test_plot_irf_rejects_unknown_color_by(irf_setup):
    _model, irf = irf_setup
    with pytest.raises(ValueError, match="color_by must be"):
        plot_irf(irf, color_by="variable")


def test_plot_irf_bad_var_raises(irf_setup):
    _model, irf = irf_setup
    with pytest.raises(ValueError, match="variable 'Invalid' not found among available:"):
        plot_irf(irf, vars_to_plot=["Y", "C", "Invalid"])


def test_plot_irf_bad_shock_raises(irf_setup):
    _model, irf = irf_setup
    with pytest.raises(ValueError, match=r"shock 'Invalid' not found among available: "):
        plot_irf(irf, vars_to_plot=["Y", "C"], shocks_to_plot=["epsilon_Y", "Invalid"])


@pytest.mark.parametrize("legend_kwargs", [None, {"loc": "upper right"}], ids=["default_kwargs", "custom_kwargs"])
def test_plot_irf_legend_on_figure_names_plotted_shocks(irf_setup, legend_kwargs):
    _model, irf = irf_setup
    fig = plot_irf(irf, vars_to_plot=["Y", "C"], shocks_to_plot=["epsilon_Y"], legend=True, legend_kwargs=legend_kwargs)
    assert all(axis.get_legend() is None for axis in fig.axes)
    assert len(fig.legends) == 1
    assert [text.get_text() for text in fig.legends[0].get_texts()] == ["epsilon_Y"]


def test_plot_irf_multiple_scenarios_legend_lists_each_shock_once(irf_setup):
    model, irf = irf_setup
    fig = plot_irf([irf, irf], vars_to_plot=["Y"], legend=True)
    shock_names = [shock.base_name for shock in model.shocks]
    assert [text.get_text() for text in fig.legends[0].get_texts()] == shock_names
    assert [text.get_text() for text in fig.axes[0].get_legend().get_texts()] == ["Scenario 0", "Scenario 1"]


@pytest.mark.parametrize(
    "n_vars, expected_xlabels",
    [(4, ["", "", "time", "time"]), (5, ["", "", "time", "time", "time"])],
    ids=["full_last_row", "partial_last_row"],
)
def test_plot_irf_keeps_x_ticks_on_bottom_panels_only(irf_setup, n_vars, expected_xlabels):
    # A partial last row leaves panels in the row above without a panel underneath, so both rows keep their ticks.
    model, irf = irf_setup
    vars_to_plot = [v.base_name for v in model.variables][:n_vars]
    fig = plot_irf(irf, vars_to_plot=vars_to_plot, n_cols=2)
    assert [ax.get_xlabel() for ax in fig.axes] == expected_xlabels


def test_plot_irf_rejects_unsupported_container(irf_setup):
    _model, irf = irf_setup
    with pytest.raises(TypeError, match="irf must be a Dataset or DataArray, a list of them, or a dict"):
        plot_irf((irf,))


def test_plot_irf_rejects_non_list_vars_to_plot(irf_setup):
    _model, irf = irf_setup
    with pytest.raises(TypeError, match="Expected str or list for variable"):
        plot_irf(irf, vars_to_plot=("Y",))


@pytest.mark.parametrize(
    "kwargs, n_axes",
    [({}, 9), ({"params_to_plot": ["alpha", "beta"]}, 4)],
    ids=["defaults", "subset"],
)
def test_plot_solvability(solvability_data, kwargs, n_axes):
    fig = plot_solvability(solvability_data, **kwargs)
    assert len(fig.axes) == n_axes


def test_plot_solvability_hides_upper_triangle(solvability_data):
    fig = plot_solvability(solvability_data)
    # Three parameters -> the strict upper triangle (3 panels) is hidden.
    assert sum(not ax.get_visible() for ax in fig.axes) == 3
    assert [ax.get_xlabel() for ax in fig.axes[-3:]] == ["alpha", "beta", "rho"]


def test_plot_solvability_legend_names_every_failure_stage(solvability_data):
    fig = plot_solvability(solvability_data)
    stages = solvability_data["failure_step"].fillna("success").unique()
    expected = sorted(stage.replace("_", " ").title() for stage in stages)
    assert sorted(text.get_text() for text in fig.legends[0].get_texts()) == expected


def test_plot_solvability_skips_constant_and_diagnostic_columns(solvability_data):
    rng = np.random.default_rng(0)
    n = len(solvability_data)
    data = solvability_data.assign(
        fixed=1.0, norm_deterministic=rng.uniform(size=n), norm_stochastic=rng.uniform(size=n)
    )
    fig = plot_solvability(data)
    assert len(fig.axes) == 9
    assert [ax.get_xlabel() for ax in fig.axes[-3:]] == ["alpha", "beta", "rho"]


def test_plot_solvability_single_parameter_draws_one_density_panel(solvability_data):
    fig = plot_solvability(solvability_data, params_to_plot=["alpha"])
    assert len(fig.axes) == 1
    assert fig.axes[0].get_visible()


def test_plot_solvability_bad_param_raises(solvability_data):
    with pytest.raises(ValueError, match="Parameter 'bogus' not found"):
        plot_solvability(solvability_data, params_to_plot=["alpha", "bogus"])


def test_plot_solvability_summary(solvability_data):
    fig = plot_solvability_summary(solvability_data)
    n_categories = solvability_data["failure_step"].fillna("success").nunique()
    assert len(fig.axes) == 1
    # One stacked bar segment per failure-step category present in the data, spanning the full unit bar.
    assert len(fig.axes[0].patches) == n_categories
    assert sum(patch.get_width() for patch in fig.axes[0].patches) == pytest.approx(1.0)


def test_plot_solvability_summary_all_success_draws_one_full_segment(solvability_data):
    fig = plot_solvability_summary(solvability_data.assign(failure_step=None))
    patches = fig.axes[0].patches
    assert len(patches) == 1
    assert patches[0].get_width() == pytest.approx(1.0)
    assert [text.get_text() for text in fig.axes[0].get_legend().get_texts()] == ["Success"]


@pytest.mark.parametrize("plot_circle, n_lines", [(True, 1), (False, 0)], ids=["circle", "no_circle"])
def test_plot_eigenvalues_unit_circle_toggle(one_block_model, plot_circle, n_lines):
    fig = plot_eigenvalues(one_block_model, linearize_model_kwargs=LINEARIZE_KW, plot_circle=plot_circle)
    assert len(fig.axes[0].get_lines()) == n_lines


def test_plot_eigenvalues_draws_on_given_figure(one_block_model):
    fig, axis = plt.subplots()
    returned = plot_eigenvalues(one_block_model, linearize_model_kwargs=LINEARIZE_KW, fig=fig)
    assert returned is fig
    assert len(axis.findobj(PathCollection)) == 1


def test_plot_eigenvalues_leaves_caller_kwargs_unchanged(one_block_model):
    linearize_kwargs = dict(LINEARIZE_KW)
    plot_eigenvalues(one_block_model, linearize_model_kwargs=linearize_kwargs, alpha=0.4)
    assert linearize_kwargs == LINEARIZE_KW


def _eigenvalue_scatter(fig):
    return fig.axes[0].findobj(PathCollection)[0]


def test_plot_eigenvalues_drops_infinite_and_colors_unstable(one_block_model):
    # The docstring promises that eigenvalues with modulus above 10 are dropped and those above 1 are drawn in red.
    inf_cutoff = 10
    data = check_bk_condition(one_block_model, return_value="dataframe", verbose=False, steady_state_kwargs=SS_KW)
    finite = data[data["Modulus"] < inf_cutoff]
    n_infinite = len(data) - len(finite)
    assert n_infinite > 0

    fig = plot_eigenvalues(one_block_model, linearize_model_kwargs=LINEARIZE_KW)
    scatter = _eigenvalue_scatter(fig)
    red = mcolors.to_rgba("tab:red")
    n_red = sum(tuple(color) == red for color in scatter.get_facecolors())

    np.testing.assert_allclose(scatter.get_offsets().data, finite[["Real", "Imaginary"]].to_numpy())
    assert n_red == (finite["Modulus"] > 1.0).sum()
    assert f"{n_infinite} Eigenvalues with Infinity Modulus not shown" in fig.axes[0].get_title()


def test_plot_eigenvalues_explicit_matrices_match_model(one_block_model):
    A, B, C, D = one_block_model.linearize_model(verbose=False, steady_state_kwargs=SS_KW)
    explicit = plot_eigenvalues(one_block_model, A=A, B=B, C=C, D=D)
    from_model = plot_eigenvalues(one_block_model, linearize_model_kwargs=LINEARIZE_KW)

    np.testing.assert_allclose(
        _eigenvalue_scatter(explicit).get_offsets().data, _eigenvalue_scatter(from_model).get_offsets().data
    )


def test_plot_eigenvalues_parameter_updates_move_eigenvalues(one_block_model):
    baseline = plot_eigenvalues(one_block_model, linearize_model_kwargs=LINEARIZE_KW)
    updated = plot_eigenvalues(one_block_model, linearize_model_kwargs=LINEARIZE_KW, beta=0.9)

    baseline_points = _eigenvalue_scatter(baseline).get_offsets().data
    updated_points = _eigenvalue_scatter(updated).get_offsets().data
    assert baseline_points.shape == updated_points.shape
    assert not np.allclose(baseline_points, updated_points)


@pytest.mark.parametrize(
    "kwargs, expected_params, expected_perturbation",
    [
        ({}, ["alpha", "delta", "beta", "gamma", "rho"], "1.0%"),
        ({"params_to_plot": ["alpha", "rho"]}, ["alpha", "rho"], "1.0%"),
        ({"plot_circle": False, "n_cols": 2}, ["alpha", "delta", "beta", "gamma", "rho"], "1.0%"),
        ({"perturbation": 0.05, "figsize": (8, 8), "dpi": 80}, ["alpha", "delta", "beta", "gamma", "rho"], "5.0%"),
    ],
    ids=["defaults", "subset", "no_circle_ncols", "perturbation"],
)
def test_plot_eigenvalue_sensitivity_one_panel_per_parameter(
    one_block_model, sensitivity_data, kwargs, expected_params, expected_perturbation
):
    fig = plot_eigenvalue_sensitivity(one_block_model, sensitivity_data=sensitivity_data, **kwargs)
    assert [ax.get_title().split(":")[0] for ax in fig.axes] == expected_params
    assert f"({expected_perturbation} perturbation)" in fig.get_suptitle()


def test_plot_eigenvalue_sensitivity_reports_filtered_count(one_block_model, sensitivity_data):
    n_eigenvalues = sensitivity_data.sizes["eigenvalue"]
    modulus = sensitivity_data.eigenvalues.sel(component="modulus")
    n_zero = int((modulus < 1e-6).sum())
    n_infinite = int(np.isinf(modulus).sum())
    assert 0 < n_zero < n_eigenvalues

    zeros_and_infinite = plot_eigenvalue_sensitivity(
        one_block_model, sensitivity_data=sensitivity_data, filter_infinite=False
    )
    everything = plot_eigenvalue_sensitivity(one_block_model, sensitivity_data=sensitivity_data, inf_tol=0.0)

    assert f"{n_zero + n_infinite} zero/infinite eigenvalues not shown" in zeros_and_infinite.get_suptitle()
    assert f"{n_eigenvalues} zero/infinite eigenvalues not shown" in everything.get_suptitle()


def test_plot_eigenvalue_sensitivity_computes_data_at_given_parameters(one_block_model):
    fig = plot_eigenvalue_sensitivity(
        one_block_model,
        params_to_plot=["beta", "rho"],
        verbose=False,
        steady_state_kwargs={"progressbar": False},
        beta=0.9,
    )
    titles = [ax.get_title() for ax in fig.axes]
    assert titles[0].startswith("beta: 0.9 -> ")
    assert titles[1].startswith("rho: 0.95 -> ")


def test_plot_eigenvalue_sensitivity_bad_param_raises(one_block_model, sensitivity_data):
    with pytest.raises(ValueError, match="Parameter 'bogus' not found"):
        plot_eigenvalue_sensitivity(one_block_model, sensitivity_data=sensitivity_data, params_to_plot=["bogus"])


def test_plot_eigenvalue_sensitivity_empty_params_raises(one_block_model, sensitivity_data):
    with pytest.raises(ValueError, match="No parameters to plot"):
        plot_eigenvalue_sensitivity(one_block_model, sensitivity_data=sensitivity_data, params_to_plot=[])


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"cmap": "viridis"},
        {"annotation_kwargs": {"threshold": 0.5, "fontsize": 5}},
        {"heatmap_kwargs": {"interpolation": "antialiased"}},
        {"figsize": (5, 5), "dpi": 110, "cbarlabel": "Cov"},
    ],
    ids=["defaults", "cmap", "annotation_kwargs", "heatmap_kwargs", "cbarlabel"],
)
def test_plot_covariance_matrix(cov_matrix, kwargs):
    fig = plot_covariance_matrix(cov_matrix, **kwargs)
    image = fig.findobj(AxesImage)[0]
    np.testing.assert_allclose(image.get_array().data, cov_matrix.to_numpy())
    assert [label.get_text() for label in image.axes.get_xticklabels()] == list(cov_matrix.columns)
    assert len(image.axes.texts) == cov_matrix.size


def test_plot_covariance_matrix_subset(cov_matrix):
    fig = plot_covariance_matrix(cov_matrix, vars_to_plot=["C", "K"])
    image = fig.findobj(AxesImage)[0]
    np.testing.assert_allclose(image.get_array().data, cov_matrix.loc[["C", "K"], ["C", "K"]].to_numpy())
    assert [label.get_text() for label in image.axes.get_yticklabels()] == ["C", "K"]


def test_plot_heatmap_returns_image_and_colorbar(cov_matrix):
    im, cbar = plot_heatmap(cov_matrix, cbarlabel="Cov")
    assert isinstance(im, AxesImage)
    assert isinstance(cbar, Colorbar)
    assert cbar.ax.get_ylabel() == "Cov"


def test_plot_heatmap_draws_on_given_axis(cov_matrix):
    _fig, axis = plt.subplots()
    im, _ = plot_heatmap(cov_matrix, ax=axis)
    assert im.axes is axis


def test_plot_heatmap_non_square_tick_labels():
    data = pd.DataFrame(np.zeros((2, 3)), index=["a", "b"], columns=["x", "y", "z"])
    im, _ = plot_heatmap(data)
    assert [label.get_text() for label in im.axes.get_xticklabels()] == ["x", "y", "z"]
    assert [label.get_text() for label in im.axes.get_yticklabels()] == ["a", "b"]


@pytest.mark.parametrize("data", [[[1, 2], [3, 4]], pd.DataFrame([[1, 2], [3, 4]])], ids=["list", "dataframe"])
def test_annotate_heatmap_uses_given_data(data):
    im, _ = plot_heatmap(pd.DataFrame(np.zeros((2, 2))))
    texts = annotate_heatmap(im, data=data, valfmt="{x:.0f}")
    assert [text.get_text() for text in texts] == ["1", "2", "3", "4"]


@pytest.mark.parametrize("valfmt", ["{x:.1f}", StrMethodFormatter("{x:.1f}")], ids=["str", "formatter"])
def test_annotate_heatmap_threshold_splits_text_colors(valfmt):
    im, _ = plot_heatmap(pd.DataFrame([[0.0, 1.0], [2.0, 3.0]]))
    texts = annotate_heatmap(im, valfmt=valfmt, threshold=1.5, textcolors=("navy", "ivory"))
    assert [text.get_text() for text in texts] == ["0.0", "1.0", "2.0", "3.0"]
    assert [text.get_color() for text in texts] == ["navy", "navy", "ivory", "ivory"]


@pytest.mark.parametrize("cmap", ["viridis", plt.get_cmap("viridis")], ids=["name", "colormap"])
def test_set_axis_cmap_accepts_name_and_colormap(cmap):
    axis = plt.figure().add_subplot()
    set_axis_cmap(axis, cmap)
    first_color = axis.plot([0, 1])[0].get_color()
    assert np.allclose(mcolors.to_rgba(first_color), plt.get_cmap("viridis")(0.0))


def test_set_axis_cmap_none_restores_default_cycle():
    axis = plt.figure().add_subplot()
    set_axis_cmap(axis, "viridis")
    set_axis_cmap(axis, None)
    first_color = axis.plot([0, 1])[0].get_color()
    assert first_color == plt.rcParams["axes.prop_cycle"].by_key()["color"][0]


@pytest.mark.parametrize("vars_to_plot", [["C", "K", "A"], ["C"]], ids=["three", "one"])
def test_plot_acf_subset_titles(acf_data, vars_to_plot):
    fig = plot_acf(acf_data, vars_to_plot=vars_to_plot)
    assert [ax.get_title() for ax in fig.axes] == vars_to_plot


def test_plot_acf_defaults_plots_all_variables(acf_data, one_block_model):
    fig = plot_acf(acf_data)
    assert [ax.get_title() for ax in fig.axes] == [v.base_name for v in one_block_model.variables]


def test_plot_acf_n_cols_none_uses_default(acf_data, one_block_model):
    fig = plot_acf(acf_data, n_cols=None)
    assert len(fig.axes) == len(one_block_model.variables)


def test_plot_acf_bad_var_raises(acf_data):
    with pytest.raises(ValueError, match="Cannot plot"):
        plot_acf(acf_data, vars_to_plot=["K", "C", "Invalid"])


def test_plot_acf_rejects_tensor_without_two_variable_dims(acf_data):
    with pytest.raises(ValueError, match="two variable dimensions"):
        plot_acf(acf_data.isel(variable_aux=0))


def test_plot_acf_forest_axis_count(posterior_acf):
    # A tensor carrying chain/draw renders one panel per variable as a forest.
    fig = plot_acf(posterior_acf)
    assert len(fig.axes) == posterior_acf.sizes["variable"]


def test_plot_acf_intervals_use_sample_dims_and_skip_nan_draws(posterior_acf):
    samples = posterior_acf.stack(sample=["chain", "draw"]).drop_vars(["sample", "chain", "draw"])
    samples[{"lag": 1, "variable": 0, "variable_aux": 0, "sample": 0}] = np.nan

    fig = plot_acf(samples, vars_to_plot=["Y"], sample_dims=("sample",), ci_probs=(0.5, 0.94))
    outer_sticks = fig.axes[0].collections[0].get_segments()

    clean = samples.sel(variable="Y", variable_aux="Y", lag=1).dropna("sample")
    expected = azs.hdi(clean, prob=0.94, dim=["sample"]).values
    np.testing.assert_allclose(outer_sticks[1][:, 1], expected)


def test_plot_acf_reference_adds_data_legend(posterior_acf, reference_acf):
    fig = plot_acf(posterior_acf, reference=reference_acf)
    legend_texts = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert "data" in legend_texts


def test_plot_acf_multiple_models_legend_and_axes(posterior_acf):
    fig = plot_acf({"levels": posterior_acf, "growth": posterior_acf}, vars_to_plot=["Y", "C"])
    legend_texts = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert legend_texts == ["levels", "growth"]
    assert len(fig.axes) == 2


@pytest.mark.parametrize("kalman_output", ["predicted", "filtered", "smoothed"])
@pytest.mark.parametrize("vars_to_plot", [["Y"], ["Y", "C"], ["Y", "C", "L"]])
def test_plot_kalman_filter(prior_idata, kalman_output, vars_to_plot):
    idata, fake_data = prior_idata
    fig = plot_kalman_filter(
        idata["conditional_prior"],
        fake_data,
        kalman_output=kalman_output,
        group="prior",
        vars_to_plot=vars_to_plot,
    )
    assert len(fig.axes) == len(vars_to_plot)
    assert all(axis.get_title() in vars_to_plot for axis in fig.axes)


@pytest.mark.parametrize(
    "variable, n_lines",
    [("Y", 2), ("K", 1)],
    ids=["observed_gets_data_line", "latent_has_no_data_line"],
)
def test_plot_kalman_filter_overlays_data_only_for_observed_states(prior_idata, variable, n_lines):
    idata, fake_data = prior_idata
    fig = plot_kalman_filter(idata["conditional_prior"], fake_data, group="prior", vars_to_plot=[variable])
    assert len(fig.axes[0].get_lines()) == n_lines
    assert len(fig.axes[0].findobj(PolyCollection)) == 1


def test_plot_kalman_filter_draws_on_given_figure(prior_idata):
    idata, fake_data = prior_idata
    fig = plt.figure()
    returned = plot_kalman_filter(idata["conditional_prior"], fake_data, group="prior", vars_to_plot=["Y"], fig=fig)
    assert returned is fig
    assert len(fig.axes) == 1


def test_plot_kalman_filter_accepts_mixed_case_output(prior_idata):
    idata, fake_data = prior_idata
    fig = plot_kalman_filter(
        idata["conditional_prior"], fake_data, kalman_output="Filtered", group="prior", vars_to_plot=["Y"]
    )
    assert len(fig.axes) == 1


@pytest.mark.parametrize("ylabel, expected", [("Level", "Level"), (None, "")], ids=["custom", "none"])
def test_plot_kalman_filter_ylabel(prior_idata, ylabel, expected):
    idata, fake_data = prior_idata
    fig = plot_kalman_filter(
        idata["conditional_prior"], fake_data, group="prior", vars_to_plot=["Y", "C"], ylabel=ylabel
    )
    assert [axis.get_ylabel() for axis in fig.axes] == [expected, expected]


def test_plot_kalman_filter_bad_output_raises(prior_idata):
    idata, fake_data = prior_idata
    with pytest.raises(ValueError, match='kalman_output must be one of "filtered", "predicted", "smoothed"'):
        plot_kalman_filter(idata["conditional_prior"], fake_data, kalman_output="bogus", group="prior")


@pytest.mark.parametrize("vars_to_plot", [["Y"], ["Y", "C", "L"]], ids=["one", "three"])
def test_plot_kalman_filter_observed(prior_idata, vars_to_plot):
    # observed=True switches to the observed_state coord and the *_observed variables.
    idata, fake_data = prior_idata
    fig = plot_kalman_filter(
        idata["conditional_prior"],
        fake_data,
        kalman_output="predicted",
        group="prior",
        vars_to_plot=vars_to_plot,
        observed=True,
    )
    assert len(fig.axes) == len(vars_to_plot)
    assert all(axis.get_title() in vars_to_plot for axis in fig.axes)


def test_all_exports_every_public_function():
    public = {
        name
        for name, obj in vars(gEconpy.plotting).items()
        if callable(obj) and not name.startswith("_") and getattr(obj, "__module__", None) == "gEconpy.plotting"
    }
    assert set(gEconpy.plotting.__all__) == public
    assert gEconpy.plotting.__all__ == sorted(gEconpy.plotting.__all__)


def test_plot_priors_plots_all_priors(ss_mod):
    fig = plot_priors(ss_mod)
    titles = [ax.get_title() for ax in fig.axes]
    assert len(titles) == len(ss_mod.shock_priors | ss_mod.param_priors)


def test_plot_priors_accepts_model(rbc_model):
    fig = plot_priors(rbc_model)
    titles = [ax.get_title().split("\n")[0] for ax in fig.axes]
    assert titles == [*rbc_model.param_priors, "sigma_A"]


@pytest.mark.parametrize("var_names", [["alpha"], ["alpha", "beta", "rho_A"]], ids=["one", "three"])
def test_plot_priors_var_names_subset(ss_mod, var_names):
    fig = plot_priors(ss_mod, var_names=var_names, n_cols=6)
    assert [ax.get_title().split("\n")[0] for ax in fig.axes] == var_names


def test_plot_priors_unknown_var_name_raises(ss_mod):
    with pytest.raises(ValueError, match=r"Prior 'bogus' not found\. Available: "):
        plot_priors(ss_mod, var_names=["alpha", "bogus"])


def test_plot_priors_marks_initial_values(ss_mod):
    def n_initial_value_marks(fig):
        return sum(
            1
            for ax in fig.axes
            for line in ax.get_lines()
            if line.get_linestyle() == "--" and len(set(np.ravel(line.get_xdata()))) == 1
        )

    marked = plot_priors(ss_mod, mark_initial_value=True)
    unmarked = plot_priors(ss_mod, mark_initial_value=False)
    assert n_initial_value_marks(marked) == len(marked.axes)
    assert n_initial_value_marks(unmarked) == 0


def test_plot_corner_grid_shape(prior_idata):
    idata, _ = prior_idata
    var_names = list(idata.prior.data_vars)[:3]
    fig = plot_corner(idata, group="prior", var_names=var_names)
    k = len(var_names)
    assert len(fig.axes) == k * k
    assert sum(not ax.get_visible() for ax in fig.axes) == k * (k - 1) // 2


def test_plot_corner_axis_labels(prior_idata):
    idata, _ = prior_idata
    var_names = list(idata.prior.data_vars)[:2]
    fig = plot_corner(idata, group="prior", var_names=var_names)
    # Off-diagonal lower-left axis is at row=1, col=0 -> index 2.
    ax = fig.axes[2]
    assert ax.get_xlabel() == var_names[0]
    assert ax.get_ylabel() == var_names[1]


@pytest.mark.parametrize("layout", ["tight", "constrained", "none"])
def test_plot_corner_accepts_any_layout_engine(prior_idata, layout):
    idata, _ = prior_idata
    var_names = list(idata.prior.data_vars)[:2]
    fig = plot_corner(idata, group="prior", var_names=var_names, figure_kwargs={"layout": layout})
    assert len(fig.axes) == 4


def test_plot_corner_missing_group_raises(prior_idata):
    idata, _ = prior_idata
    with pytest.raises(ValueError, match="idata object with a posterior group"):
        plot_corner(idata, group="posterior")


def test_plot_corner_bad_var_raises(prior_idata):
    idata, _ = prior_idata
    valid = next(iter(idata.prior.data_vars))
    with pytest.raises(ValueError, match=r'Variable "bad" not found in idata\[prior\]'):
        plot_corner(idata, group="prior", var_names=[valid, "bad"])


def test_plot_corner_colorby_adds_scatter(prior_idata):
    idata, _ = prior_idata
    x, y, colorby = list(idata.prior.data_vars)[:3]
    fig = plot_corner(idata, group="prior", var_names=[x, y], colorby=colorby)
    ax = fig.axes[2]
    scatters = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert len(scatters) >= 1


def test_plot_corner_missing_colorby_raises(prior_idata):
    idata, _ = prior_idata
    var_names = list(idata.prior.data_vars)[:2]
    with pytest.raises(ValueError, match=r'colorby "missing" not found in idata\[prior\]'):
        plot_corner(idata, group="prior", var_names=var_names, colorby="missing")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"var_names": ["alpha", "beta", "sigma"]},
        {"var_names": ["alpha", "beta"], "n_cols": 1},
        {"var_names": ["alpha"], "fig_kwargs": {"figsize": (6, 4), "dpi": 110}},
    ],
    ids=["three_vars", "n_cols", "fig_kwargs"],
)
def test_plot_posterior_with_prior(fake_posterior_idata, kwargs):
    fig = plot_posterior_with_prior(fake_posterior_idata, prior_dict={}, **kwargs)
    assert [ax.get_title() for ax in fig.axes] == kwargs["var_names"]


def test_plot_posterior_with_prior_overlays_prior(fake_posterior_idata):
    def orange_lines(fig):
        target = mcolors.to_rgba("tab:orange")
        return [line for ax in fig.axes for line in ax.get_lines() if mcolors.to_rgba(line.get_color()) == target]

    without_prior = plot_posterior_with_prior(fake_posterior_idata, var_names=["alpha", "beta"], prior_dict={})
    with_prior = plot_posterior_with_prior(
        fake_posterior_idata, var_names=["alpha", "beta"], prior_dict={"alpha": pz.Beta(2.0, 5.0)}
    )
    # The single prior entry adds exactly one orange density curve.
    assert len(orange_lines(without_prior)) == 0
    assert len(orange_lines(with_prior)) == 1


def test_plot_posterior_with_prior_marks_true_values(fake_posterior_idata):
    true_values = xr.Dataset({"alpha": xr.DataArray(0.3), "beta": xr.DataArray(-0.5)})
    fig = plot_posterior_with_prior(
        fake_posterior_idata,
        var_names=["alpha", "beta"],
        prior_dict={},
        true_values=true_values,
    )
    black = mcolors.to_rgba("k")
    marked_x = {
        round(float(np.ravel(line.get_xdata())[0]), 4)
        for ax in fig.axes
        for line in ax.get_lines()
        if line.get_linestyle() == "--"
        and mcolors.to_rgba(line.get_color()) == black
        and len(set(np.ravel(line.get_xdata()))) == 1
    }
    assert {0.3, -0.5} <= marked_x


def test_plot_posterior_with_prior_accepts_one_shot_iterable(fake_posterior_idata):
    # A generator must survive being measured with len() and iterated more than once.
    fig = plot_posterior_with_prior(
        fake_posterior_idata,
        var_names=(name for name in ["alpha", "beta"]),
        prior_dict={},
    )
    assert [ax.get_title() for ax in fig.axes] == ["alpha", "beta"]


def _matrix_dsge_stub(n_shocks):
    return SimpleNamespace(
        k_posdef=n_shocks,
        shocks=[SimpleNamespace(base_name=f"epsilon_{n}") for n in range(n_shocks)],
    )


@pytest.mark.parametrize(
    "kwargs, n_visible",
    [
        ({}, 3),
        ({"symmetrical": False}, 9),
        ({"subplot_kwargs": {"figsize": (6, 6), "dpi": 90}}, 3),
    ],
    ids=["symmetrical_hides_upper_triangle", "not_symmetrical_shows_all", "subplot_kwargs"],
)
def test_plot_estimated_matrix_panel_visibility(fake_posterior_idata, kwargs, n_visible):
    fig = plot_estimated_matrix(fake_posterior_idata, _matrix_dsge_stub(3), matrix_name="state_chol_corr", **kwargs)
    assert len(fig.axes) == 9
    assert sum(ax.get_visible() for ax in fig.axes) == n_visible


def test_plot_estimated_matrix_marks_posterior_mean(fake_posterior_idata):
    fig = plot_estimated_matrix(fake_posterior_idata, _matrix_dsge_stub(3), matrix_name="state_chol_corr")
    posterior_mean = fake_posterior_idata.posterior["state_chol_corr"].mean(["chain", "draw"]).values

    # Row 1, column 0 is the first visible panel of the lower triangle.
    axis = fig.axes[3]
    point = axis.findobj(PathCollection)[0].get_offsets().data
    np.testing.assert_allclose(point, [[posterior_mean[1, 0], 0.0]])
    assert axis.get_ylabel() == "1"


def test_plot_estimated_matrix_single_shock(fake_posterior_idata):
    # k_posdef=1 makes plt.subplots return a bare Axes unless squeeze=False keeps ax[i, j] indexing valid.
    fig = plot_estimated_matrix(fake_posterior_idata, _matrix_dsge_stub(1), matrix_name="state_chol_corr")
    assert len(fig.axes) == 1
