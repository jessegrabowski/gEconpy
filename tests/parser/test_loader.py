import pytest
import sympy as sp

from gEconpy.data.examples import get_example_gcn
from gEconpy.exceptions import DuplicateParameterError
from gEconpy.parser.ast import GCNBlock
from gEconpy.parser.error_catalog import ErrorCode
from gEconpy.parser.errors import GCNSemanticError
from gEconpy.parser.loader import (
    ast_block_to_calibration,
    ast_block_to_variables_and_shocks,
    ast_model_to_primitives,
    load_gcn_file,
    load_gcn_string,
)
from gEconpy.parser.preprocessor import quick_parse
from tests.conftest import TEST_GCNS


def parse_single_block(source: str) -> GCNBlock:
    return quick_parse(source).blocks[0]


class TestAstBlockToCalibration:
    def test_extracts_simple_params(self):
        block = parse_single_block("block TEST { calibration { alpha = 0.35; beta = 0.99; }; };")
        param_dict, calib_dict, dists = ast_block_to_calibration(block)

        assert set(param_dict) == {"alpha", "beta"}
        assert len(calib_dict) == 0
        assert len(dists) == 0

    def test_prior_initial_value_lands_in_param_dict(self):
        block = parse_single_block("block TEST { calibration { alpha ~ Beta(alpha=2, beta=5) = 0.35; }; };")
        param_dict, _calib_dict, dists = ast_block_to_calibration(block)

        assert "alpha" in dists
        assert param_dict["alpha"] == 0.35

    def test_prior_without_initial_value_leaves_param_dict_empty(self):
        block = parse_single_block("block TEST { calibration { alpha ~ Beta(alpha=2, beta=5); }; };")
        param_dict, _calib_dict, dists = ast_block_to_calibration(block)

        assert list(dists) == ["alpha"]
        assert len(param_dict) == 0

    def test_extracts_calibrating_equations(self):
        block = parse_single_block("block TEST { calibration { L[ss] / K[ss] = 0.36 -> alpha; }; };")
        _param_dict, calib_dict, _dists = ast_block_to_calibration(block)

        assert "alpha" in calib_dict.to_string()


class TestAstBlockToVariablesAndShocks:
    def test_controls_and_equation_lhs_are_variables(self):
        block = parse_single_block("block TEST { controls { C[], K[], L[]; }; identities { Y[] = C[] + I[]; }; };")
        variables, shocks = ast_block_to_variables_and_shocks(block)

        assert {v.base_name for v in variables} == {"C", "K", "L", "Y"}
        assert shocks == []

    def test_extracts_shocks(self):
        block = parse_single_block("block TEST { shocks { epsilon_A[], epsilon_B[]; }; };")
        _variables, shocks = ast_block_to_variables_and_shocks(block)

        assert {s.base_name for s in shocks} == {"epsilon_A", "epsilon_B"}


class TestAstModelToPrimitives:
    def test_full_model(self):
        source = """
        block Household
        {
            controls { C[], K[]; };
            objective { U[] = log(C[]) + beta * E[][U[1]]; };
            constraints { C[] + K[] = Y[] : lambda[]; };

            shocks { epsilon[]; };

            calibration
            {
                beta = 0.99;
            };
        };

        block Firm
        {
            identities
            {
                Y[] = A[] * K[-1] ^ alpha;
                log(A[]) = rho * log(A[-1]) + epsilon[];
            };

            calibration
            {
                alpha = 0.35;
                rho = 0.95;
            };
        };
        """
        primitives = ast_model_to_primitives(quick_parse(source))

        assert len(primitives.equations) == 6
        assert [v.base_name for v in primitives.variables] == ["A", "C", "K", "U", "Y", "lambda"]
        assert [s.base_name for s in primitives.shocks] == ["epsilon"]
        assert set(primitives.param_dict) == {"alpha", "beta", "rho"}
        assert set(primitives.block_dict) == {"Household", "Firm"}

    def test_same_parameter_calibrated_in_two_blocks_raises(self):
        source = "block A { calibration { alpha = 0.3; }; }; block B { calibration { alpha = 0.4; }; };"
        with pytest.raises(DuplicateParameterError):
            ast_model_to_primitives(quick_parse(source))

    @pytest.mark.filterwarnings("ignore::gEconpy.exceptions.DeprecatedAssumptionsBlockWarning")
    def test_value_contradicting_an_assumption_names_the_conflict(self):
        source = (
            "assumptions { positive { alpha; }; }; "
            "block A { calibration { alpha = 0; }; identities { C[] = alpha; }; };"
        )
        with pytest.raises(ValueError, match=r"'alpha = 0' is impossible.*alpha \(.*positive.*drop the conflicting"):
            ast_model_to_primitives(quick_parse(source))

    def test_self_referential_calibration_is_rejected(self):
        source = "block A { calibration { alpha = alpha; }; identities { C[] = alpha; }; };"
        with pytest.raises(ValueError, match=r"'alpha = alpha' is always true.*correct the value"):
            ast_model_to_primitives(quick_parse(source))

    def test_shocks_not_in_variables(self):
        source = "block TEST { shocks { epsilon[]; }; identities { C[] = epsilon[]; }; };"
        primitives = ast_model_to_primitives(quick_parse(source))

        assert [s.base_name for s in primitives.shocks] == ["epsilon"]
        assert [v.base_name for v in primitives.variables] == ["C"]

    def test_tryreduce_resolves_to_variables_and_drops_unknown_names(self):
        source = "tryreduce { U[], NOT_A_VARIABLE[]; }; block TEST { identities { U[] = C[]; C[] = 1; }; };"
        primitives = ast_model_to_primitives(quick_parse(source))

        assert [v.base_name for v in primitives.tryreduce] == ["U"]

    def test_steady_state_definitions_are_substituted_into_identities(self):
        source = """
        block Steady_State { definitions { a = 2; }; identities { C[ss] = a * 3; K[ss] = C[ss] + 1; }; };
        block TEST { identities { C[] = 1; K[] = 2; }; };
        """
        primitives = ast_model_to_primitives(quick_parse(source))

        assert primitives.ss_solution_dict == {"C_ss": 6.0, "K_ss": 7.0}

    def test_a_solver_call_is_kept_apart_from_the_formulas(self):
        source = """
        block Steady_State { identities { K[ss] = 2 * w[ss]; w[ss] = root(K[ss] - 4, method=newton, x0=1); }; };
        block TEST { identities { K[] = 2 * w[]; w[] = 2; }; };
        """
        primitives = ast_model_to_primitives(quick_parse(source))
        (solved_variable, solve), *others = primitives.ss_solver_calls.items()

        assert not others
        assert solved_variable.name == "w_ss"
        assert (solve.call.method, solve.call.x0) == ("newton", 1.0)
        assert str(solve.expression) == "K_ss - 4"
        assert {str(k): str(v) for k, v in primitives.ss_solution_dict.to_sympy().items()} == {"K_ss": "2*w_ss"}

    def test_a_solver_call_that_does_not_depend_on_its_variable_is_an_error(self):
        source = """
        block Steady_State { identities { K[ss] = 2; w[ss] = root(K[ss] - 4, method=newton, x0=1); }; };
        block TEST { identities { K[] = 2; w[] = 2; }; };
        """
        with pytest.raises(GCNSemanticError, match="does not depend on 'w\\[ss\\]'") as excinfo:
            ast_model_to_primitives(quick_parse(source))

        assert excinfo.value.code == ErrorCode.E105

    def test_solver_calls_that_read_each_other_in_one_direction_load(self):
        source = """
        block Steady_State
        {
            identities
            {
                u[ss] = root(u[ss] - v[ss] - 1, method=newton, x0=1);
                v[ss] = root(v[ss] - 3, method=newton, x0=1);
            };
        };
        block TEST { identities { u[] = v[] + 1; v[] = 3; }; };
        """
        primitives = ast_model_to_primitives(quick_parse(source))

        assert sorted(symbol.name for symbol in primitives.ss_solver_calls) == ["u_ss", "v_ss"]

    def test_solver_calls_that_read_each_other_are_an_error(self):
        source = """
        block Steady_State
        {
            identities
            {
                u[ss] = root(u[ss] - v[ss] - 1, method=newton, x0=1);
                v[ss] = root(v[ss] + u[ss] - 3, method=newton, x0=1);
                x[ss] = root(x[ss] - u[ss], method=newton, x0=1);
            };
        };
        block TEST { identities { u[] = v[] + 1; v[] = 3 - u[]; x[] = u[]; }; };
        """
        with pytest.raises(
            GCNSemanticError, match="calls for 'u\\[ss\\]', 'v\\[ss\\]' depend on each other"
        ) as excinfo:
            ast_model_to_primitives(quick_parse(source))

        assert excinfo.value.code == ErrorCode.E106

    def test_a_call_reaching_its_variable_only_through_another_call_is_a_cycle(self):
        source = """
        block Steady_State
        {
            identities
            {
                u[ss] = root(v[ss] - 1, method=newton, x0=1);
                v[ss] = root(v[ss] - u[ss], method=newton, x0=1);
            };
        };
        block TEST { identities { u[] = v[] + 1; v[] = u[]; }; };
        """
        with pytest.raises(GCNSemanticError) as excinfo:
            ast_model_to_primitives(quick_parse(source))

        assert excinfo.value.code == ErrorCode.E106

    def test_shock_declarations_are_kept_with_the_parameters_they_name(self):
        source = """
        block TEST
        {
            shocks
            {
                epsilon[] ~ Normal(mu=0, sigma=sigma_eps);
                eta[] ~ Normal(mu=0, sigma=0.01);
                nu[] ~ StudentT(nu=nu_df, mu=0, sigma=sigma_nu);
            };
            identities { U[] = epsilon[] + eta[] + nu[]; };
            calibration
            {
                sigma_eps ~ HalfNormal(sigma=1) = 0.1;
                nu_df = 5.0;
                sigma_nu = 0.02;
            };
        };
        """
        primitives = ast_model_to_primitives(quick_parse(source))
        declarations = primitives.shock_declarations

        assert {name: declaration.dist_name for name, declaration in declarations.items()} == {
            "epsilon": "Normal",
            "eta": "Normal",
            "nu": "StudentT",
        }
        assert declarations["epsilon"].dist_kwargs["sigma"] == "sigma_eps"
        assert primitives.distribution_param_names == {"sigma_eps", "nu_df", "sigma_nu"}
        assert "sigma_eps" in primitives.distributions

    def test_shock_distribution_naming_an_unknown_parameter_raises(self):
        source = """
        block TEST
        {
            shocks { epsilon[] ~ Normal(mu=0, sigma=sigma_eps); };
            identities { U[] = epsilon[]; };
        };
        """
        with pytest.raises(GCNSemanticError, match="names 'sigma_eps', which is not a parameter") as excinfo:
            ast_model_to_primitives(quick_parse(source))

        assert excinfo.value.code == ErrorCode.E107

    def test_shock_declaration_with_an_initial_value_raises(self):
        source = """
        block TEST
        {
            shocks { epsilon[] ~ Normal(mu=0, sigma=0.01) = 0.1; };
            identities { U[] = epsilon[]; };
        };
        """
        with pytest.raises(GCNSemanticError, match=r"The shock 'epsilon' is given the value 0\.1") as excinfo:
            ast_model_to_primitives(quick_parse(source))

        assert excinfo.value.code == ErrorCode.E108

    def test_shock_declaration_with_a_nonzero_mean_raises(self):
        source = """
        block TEST
        {
            shocks { epsilon[] ~ Normal(mu=0.5, sigma=0.01); };
            identities { U[] = epsilon[]; };
        };
        """
        with pytest.raises(GCNSemanticError, match=r"The shock 'epsilon' is given the mean 0\.5") as excinfo:
            ast_model_to_primitives(quick_parse(source))

        assert excinfo.value.code == ErrorCode.E109

    @pytest.mark.parametrize("ss_name", ["Steady_State", "SteadyState", "SS", "STEADY"])
    def test_every_steady_state_block_name_is_consumed_not_solved(self, ss_name):
        source = f"""
        block {ss_name} {{ identities {{ C[ss] = 1; }}; }};
        block TEST {{ identities {{ C[] = 1; }}; }};
        """
        primitives = ast_model_to_primitives(quick_parse(source))

        assert set(primitives.block_dict) == {"TEST"}
        assert [str(k) for k in primitives.ss_solution_dict] == ["C_ss"]


class TestLoadGcnString:
    def test_simple_model(self):
        source = "block TEST { identities { Y[] = C[]; }; calibration { alpha = 0.35; }; };"
        primitives = load_gcn_string(source)

        assert len(primitives.equations) == 1
        assert {v.base_name for v in primitives.variables} == {"C", "Y"}
        assert primitives.param_dict["alpha"] == 0.35

    def test_with_distributions(self):
        source = "block TEST { calibration { alpha ~ Beta(alpha=2, beta=5) = 0.35; }; };"
        primitives = load_gcn_string(source)

        assert "alpha" in primitives.distributions
        assert primitives.param_dict["alpha"] == 0.35


RBC_VARIABLES = ["A", "C", "I", "K", "L", "TC", "U", "Y", "lambda", "mc", "r", "w"]
RBC_PARAMETERS = ["alpha", "beta", "delta", "rho_A", "sigma_C", "sigma_L"]


@pytest.mark.parametrize(
    "gcn_path, n_equations, variables, shocks, parameters, tryreduce",
    [
        (
            TEST_GCNS / "one_block_1.gcn",
            5,
            ["A", "C", "K", "U", "lambda"],
            ["epsilon"],
            ["alpha", "beta", "delta", "gamma", "rho"],
            [],
        ),
        (TEST_GCNS / "basic_rbc.gcn", 12, RBC_VARIABLES, ["epsilon_A"], RBC_PARAMETERS, ["U", "TC"]),
        (get_example_gcn("RBC"), 12, RBC_VARIABLES, ["epsilon_A"], RBC_PARAMETERS, ["U", "TC"]),
    ],
    ids=["one_block_1", "basic_rbc", "example_rbc"],
)
def test_load_gcn_file(gcn_path, n_equations, variables, shocks, parameters, tryreduce):
    primitives = load_gcn_file(gcn_path)

    assert len(primitives.equations) == n_equations
    assert [v.base_name for v in primitives.variables] == variables
    assert [s.base_name for s in primitives.shocks] == shocks
    assert list(primitives.param_dict) == parameters
    assert [v.base_name for v in primitives.tryreduce] == tryreduce


def test_symbols_block_assumptions_reach_the_sympy_symbols():
    """
    A bound declared in a symbols block attaches to the symbol, not just to the declaration store.

    Both blocks feed one assumptions store. Without the merge, migrating a file from ``assumptions`` to
    ``symbols`` silently strips every sign fact and changes how the model simplifies and solves.
    """
    source = """
        symbols
        {
            K[] { bounds = (0, None); };
            alpha { bounds = (0, 1); };
        };

        block TEST
        {
            identities { Y[] = alpha * K[-1]; };
            calibration { alpha = 0.35; };
        };
    """
    primitives = load_gcn_string(source)

    capital = next(v for v in primitives.variables if v.base_name == "K")
    share = next(p for p in primitives.param_dict.to_sympy() if p.name == "alpha")

    assert capital.is_positive is True
    assert share.assumptions0["unit_interval"] is True


def test_a_variable_and_a_parameter_of_one_name_keep_separate_assumptions():
    """The old assumptions block collapsed both onto one key, so one silently overwrote the other."""
    source = """
        symbols
        {
            beta[] { bounds = (0, 1); };
            beta { bounds = (2, None); };
        };

        block TEST
        {
            identities { Y[] = beta[] + beta; beta[] = 0.9 * beta[-1]; };
            calibration { beta = 3.0; };
        };
    """
    primitives = load_gcn_string(source)

    discount_variable = next(v for v in primitives.variables if v.base_name == "beta")
    discount_parameter = next(p for p in primitives.param_dict.to_sympy() if p.name == "beta")

    assert discount_variable.assumptions0["unit_interval"] is True
    assert "unit_interval" not in discount_parameter.assumptions0
