import pytest
import sympy as sp

from gEconpy.classes.time_aware_symbol import TimeAwareSymbol, render_latex, render_name_latex


class TestTimeSubscript:
    @pytest.mark.parametrize(
        "time_index, expected",
        [(0, "K_{t}"), (-1, "K_{t-1}"), (1, "K_{t+1}"), (-2, "K_{t-2}"), (2, "K_{t+2}"), ("ss", "K_{ss}")],
        ids=["t", "lag", "lead", "two_lags", "two_leads", "steady_state"],
    )
    def test_the_time_index_becomes_the_subscript(self, time_index, expected):
        assert sp.latex(TimeAwareSymbol("K", time_index)) == expected

    def test_a_declared_subscript_keeps_the_time_index_beside_it(self):
        """Sympy's own rendering joins the two with a space, which reads as one two-letter subscript."""
        assert sp.latex(TimeAwareSymbol("sigma_C", 0)) == r"\sigma_{C,t}"


class TestStemInference:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("alpha", r"\alpha_{t}"),
            ("beta", r"\beta_{t}"),
            ("rho", r"\rho_{t}"),
            ("Theta", r"\Theta_{t}"),
            ("Lambda", r"\Lambda_{t}"),
            ("Omega", r"\Omega_{t}"),
        ],
        ids=["alpha", "beta", "rho", "upper_theta", "upper_lambda", "upper_omega"],
    )
    def test_a_greek_name_becomes_its_letter(self, name, expected):
        assert sp.latex(TimeAwareSymbol(name, 0)) == expected

    @pytest.mark.parametrize("name", ["epsilon", "epsilon_A"], ids=["bare", "with_subscript"])
    def test_epsilon_renders_as_varepsilon(self, name):
        r"""The macro literature writes shocks with \\varepsilon, and sympy's default is the other glyph."""
        assert sp.latex(TimeAwareSymbol(name, 0)).startswith(r"\varepsilon")

    @pytest.mark.parametrize("name", ["Epsilon", "Eta", "Iota"], ids=["epsilon", "eta", "iota"])
    def test_a_greek_name_with_no_uppercase_command_falls_back_to_text(self, name):
        """Their capitals are ordinary Latin letters, so there is no command to emit."""
        assert sp.latex(TimeAwareSymbol(name, 0)) == rf"\text{{{name}}}_{{t}}"

    @pytest.mark.parametrize(
        "name, expected",
        [("mc", r"\text{mc}_{t}"), ("Div", r"\text{Div}_{t}"), ("TFP", r"\text{TFP}_{t}")],
        ids=["marginal_cost", "dividends", "acronym"],
    )
    def test_a_multi_letter_name_is_wrapped_so_it_does_not_read_as_a_product(self, name, expected):
        assert sp.latex(TimeAwareSymbol(name, 0)) == expected

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("epsilon_beta", r"\varepsilon_{\beta,t}"),
            ("shock_preference", r"\text{shock}_{\text{preference},t}"),
            ("mc_star_x", r"\text{mc}_{\text{star},x,t}"),
        ],
        ids=["greek_subscript", "word_subscript", "two_underscores"],
    )
    def test_each_subscript_is_rendered_by_the_same_rules_as_the_stem(self, name, expected):
        """Passing the tail through verbatim leaves a word italic and nests a second underscore."""
        assert sp.latex(TimeAwareSymbol(name, 0)) == expected

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("p_hat", r"\hat{p}_{t}"),
            ("pi_tilde", r"\tilde{\pi}_{t}"),
            ("mc_bar", r"\bar{\text{mc}}_{t}"),
            ("p_H_hat", r"\hat{p}_{H,t}"),
            ("x_dot_hat", r"\hat{\dot{x}}_{t}"),
        ],
        ids=["latin", "greek", "multi_letter", "after_a_subscript", "two_accents"],
    )
    def test_an_accent_part_goes_on_the_stem(self, name, expected):
        """A subscripted ``hat`` reads as a label, where the name means the accent."""
        assert sp.latex(TimeAwareSymbol(name, 0)) == expected

    @pytest.mark.parametrize("name", ["omicron", "LAMBDA", "Epsilon"], ids=["no_command", "all_caps", "no_capital"])
    def test_a_name_with_no_greek_command_falls_back_to_text(self, name):
        r"""There is no \\omicron in LaTeX, and an all-caps name is an acronym rather than a capital letter."""
        assert sp.latex(TimeAwareSymbol(name, 0)) == rf"\text{{{name}}}_{{t}}"

    @pytest.mark.parametrize("name", ["K", "C", "Y"], ids=["capital", "consumption", "output"])
    def test_a_single_letter_name_is_left_alone(self, name):
        assert sp.latex(TimeAwareSymbol(name, 0)) == rf"{name}_{{t}}"


def test_sympy_renders_the_expression_structure_around_the_symbols():
    """The point of rendering at the symbol is that sympy handles everything else without help."""
    beta = sp.Symbol("beta")
    lam, r = TimeAwareSymbol("lambda", 1), TimeAwareSymbol("r", 1)
    delta = sp.Symbol("delta")

    rendered = sp.latex(beta * (lam * r - lam * (delta - 1)) - TimeAwareSymbol("lambda", 0))

    assert rendered == (
        r"\beta \left(\lambda_{t+1} r_{t+1} - \lambda_{t+1} \left(\delta - 1\right)\right) - \lambda_{t}"
    )


class TestOverride:
    def test_an_override_without_a_subscript_takes_the_time_index_braced(self):
        symbol = TimeAwareSymbol("mc", -1)

        assert render_latex(symbol, name_override=r"\mathcal{M}") == r"{\mathcal{M}}_{t-1}"

    def test_an_override_replaces_the_declared_subscripts_too(self):
        symbol = TimeAwareSymbol("sigma_C", 1)

        assert render_latex(symbol, name_override=r"\varsigma") == r"{\varsigma}_{t+1}"

    @pytest.mark.parametrize(
        "override, expected",
        [
            (r"\hat{p}_H", r"\hat{p}_{H,t}"),
            (r"\hat{p}_{H}", r"\hat{p}_{H,t}"),
            (r"p_\alpha", r"p_{\alpha,t}"),
            (r"x^{2}", r"{x^{2}}_{t}"),
        ],
        ids=["bare_subscript", "braced_subscript", "command_subscript", "braced_superscript"],
    )
    def test_the_time_index_joins_a_subscript_the_override_ends_with(self, override, expected):
        """Appending a second subscript to a subscripted override is a hard LaTeX "Double subscript" error."""
        assert render_latex(TimeAwareSymbol("p_H_tilde", 0), name_override=override) == expected

    def test_sympys_symbol_names_setting_reaches_a_time_aware_symbol(self):
        """Sympy dispatches to ``_latex`` before ``_print_Symbol``, so the setting only works if _latex reads it."""
        symbol = TimeAwareSymbol("mc", 0)

        assert sp.latex(symbol, symbol_names={symbol: r"\mathcal{M}_{t}"}) == r"\mathcal{M}_{t}"

    def test_a_symbol_with_no_override_still_infers_its_own(self):
        overridden, plain = TimeAwareSymbol("mc", 0), TimeAwareSymbol("Div", 0)

        rendered = sp.latex(overridden + plain, symbol_names={overridden: r"\mathcal{M}_{t}"})

        assert r"\mathcal{M}_{t}" in rendered
        assert r"\text{Div}_{t}" in rendered


class TestRenderNameLatex:
    """A parameter is a plain Symbol, so sympy's default printer is what these rules replace."""

    @pytest.mark.parametrize(
        "name, expected, sympy_default",
        [
            ("mc", r"\text{mc}", "mc"),
            ("epsilon", r"\varepsilon", r"\epsilon"),
            ("Div", r"\text{Div}", "Div"),
            ("epsilon_A", r"\varepsilon_{A}", r"\epsilon_{A}"),
            ("A_bar", r"\bar{A}", "A_{bar}"),
        ],
        ids=["multi_letter", "varepsilon", "capitalized_word", "greek_with_subscript", "accent"],
    )
    def test_a_name_sympy_renders_differently(self, name, expected, sympy_default):
        assert sp.latex(sp.Symbol(name)) == sympy_default, "sympy changed; this case no longer discriminates"
        assert render_name_latex(name) == expected

    @pytest.mark.parametrize("name", ["alpha", "sigma_C", "rho_A"], ids=["greek", "subscript", "subscript_caps"])
    def test_a_name_sympy_already_renders_correctly_is_unchanged(self, name):
        assert render_name_latex(name) == sp.latex(sp.Symbol(name))

    def test_a_name_with_no_subscript_gets_no_empty_braces(self):
        assert render_name_latex("alpha") == r"\alpha"

    def test_an_override_replaces_the_whole_name_here_too(self):
        assert render_name_latex("phi_2", name_override=r"\kappa") == r"\kappa"
