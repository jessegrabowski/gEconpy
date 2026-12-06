import logging

from collections.abc import Callable
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
import pytensor.tensor as pt
import sympy as sp

from pytensor.compile.mode import Mode
from pytensor.gradient import disconnected_grad, pushforward
from pytensor.graph import vectorize_graph
from pytensor.graph.replace import graph_replace
from pytensor.graph.traversal import ancestors, explicit_graph_inputs
from pytensor.tensor import TensorVariable
from scipy import linalg
from sympytensor import as_tensor

from gEconpy.classes.containers import SymbolDictionary
from gEconpy.classes.time_aware_symbol import TimeAwareSymbol
from gEconpy.model.compile import build_symbolic_jacobians, make_cache_key
from gEconpy.model.timing import make_all_variable_time_combinations
from gEconpy.pytensorf.compile import compile_pytensor_function, rewrite_pregrad
from gEconpy.pytensorf.generalized_eig import generalized_eig
from gEconpy.utilities import get_name

_log = logging.getLogger(__name__)

_FLOAT_ZERO_TOL = 1e-8


class DROrder(NamedTuple):
    """
    Decision-rule ordering of variables and equations.

    Variables are partitioned into static, predetermined-only, mixed, and forward-only groups by their time-shift
    profile across all equations. Equations are partitioned into static, lag-only, lead-only, and both groups by the
    time shifts they reference. Reordering A, B, C and D by ``var_order`` on the columns and ``eq_order`` on the rows
    places their structural-zero blocks contiguously.

    Apply ``inv_var_order`` to the rows and columns of T and to the rows of R before handing results back to the
    Kalman path or the user, so the user-visible state vector layout is preserved. Equation reordering applies only
    to the rows of A, B, C and D, never to T or R.

    Attributes
    ----------
    var_order : ndarray
        Variable column permutation into static, predetermined-only, mixed, and forward-only order.
    inv_var_order : ndarray
        Inverse of ``var_order``, undoing it on the rows and columns of T and the rows of R.
    eq_order : ndarray
        Equation row permutation into static, lag-only, lead-only, and both order.
    inv_eq_order : ndarray
        Inverse of ``eq_order``, undoing it on the rows of A, B, C and D.
    n_static_var : int
        Number of static variables.
    n_pred_only_var : int
        Number of predetermined-only variables.
    n_mixed_var : int
        Number of variables appearing at both a lag and a lead.
    n_forward_only_var : int
        Number of forward-only variables.
    n_static_eq : int
        Number of equations referencing no time shifts.
    n_lag_only_eq : int
        Number of equations referencing lags but no leads.
    n_lead_only_eq : int
        Number of equations referencing leads but no lags.
    n_both_eq : int
        Number of equations referencing both lags and leads.
    var_has_current : ndarray of bool
        Whether each variable, in model order, appears at time t in some equation.
    """

    var_order: np.ndarray
    inv_var_order: np.ndarray
    eq_order: np.ndarray
    inv_eq_order: np.ndarray
    n_static_var: int
    n_pred_only_var: int
    n_mixed_var: int
    n_forward_only_var: int
    n_static_eq: int
    n_lag_only_eq: int
    n_lead_only_eq: int
    n_both_eq: int
    var_has_current: np.ndarray

    @property
    def n_state_var(self) -> int:
        """Number of state variables, those appearing at a lag. Dynare calls this ``nspred``."""
        return self.n_pred_only_var + self.n_mixed_var

    @property
    def lag_positions(self) -> np.ndarray:
        """Positions in decision-rule order of the variables that appear at a lag. Dynare calls these ``klag``."""
        return np.arange(self.n_static_var, self.n_static_var + self.n_state_var)

    @property
    def current_positions(self) -> np.ndarray:
        """Positions in decision-rule order of the variables that appear at time t. Dynare calls these ``kcurr``."""
        return np.flatnonzero(self.var_has_current[self.var_order])

    @property
    def lead_positions(self) -> np.ndarray:
        """Positions in decision-rule order of the variables that appear at a lead. Dynare calls these ``klead``."""
        return np.arange(self.n_static_var + self.n_pred_only_var, len(self.var_order))

    def static_mask(self, column_order: np.ndarray) -> np.ndarray:
        """Whether each column of a matrix whose variable columns follow ``column_order`` holds a static variable."""
        return np.isin(column_order, self.var_order[: self.n_static_var])

    @classmethod
    def from_model(cls, variables: list[TimeAwareSymbol], equations: list[sp.Expr]) -> "DROrder":
        """
        Classify variables and equations by the time shifts at which the variables appear.

        Parameters
        ----------
        variables : list of TimeAwareSymbol
            Model variables at time t, in model order.
        equations : list of Expr
            Model equations as sympy expressions.

        Returns
        -------
        order : DROrder
            Permutations and group sizes for the decision-rule ordering.
        """
        lag_index = {variable.set_t(-1): j for j, variable in enumerate(variables)}
        current_index = {variable.set_t(0): j for j, variable in enumerate(variables)}
        lead_index = {variable.set_t(1): j for j, variable in enumerate(variables)}

        var_has_lag = np.zeros(len(variables), dtype=bool)
        var_has_current = np.zeros(len(variables), dtype=bool)
        var_has_lead = np.zeros(len(variables), dtype=bool)
        eq_has_lag = np.zeros(len(equations), dtype=bool)
        eq_has_lead = np.zeros(len(equations), dtype=bool)

        for i, equation in enumerate(equations):
            atoms = equation.atoms(TimeAwareSymbol)
            lagged = [lag_index[atom] for atom in atoms if atom in lag_index]
            current = [current_index[atom] for atom in atoms if atom in current_index]
            led = [lead_index[atom] for atom in atoms if atom in lead_index]

            var_has_lag[lagged] = True
            var_has_current[current] = True
            var_has_lead[led] = True
            eq_has_lag[i] = bool(lagged)
            eq_has_lead[i] = bool(led)

        static_vars = np.flatnonzero(~var_has_lag & ~var_has_lead)
        pred_only_vars = np.flatnonzero(var_has_lag & ~var_has_lead)
        mixed_vars = np.flatnonzero(var_has_lag & var_has_lead)
        forward_only_vars = np.flatnonzero(~var_has_lag & var_has_lead)
        var_order = np.concatenate([static_vars, pred_only_vars, mixed_vars, forward_only_vars])

        static_eqs = np.flatnonzero(~eq_has_lag & ~eq_has_lead)
        lag_only_eqs = np.flatnonzero(eq_has_lag & ~eq_has_lead)
        lead_only_eqs = np.flatnonzero(~eq_has_lag & eq_has_lead)
        both_eqs = np.flatnonzero(eq_has_lag & eq_has_lead)
        eq_order = np.concatenate([static_eqs, lag_only_eqs, lead_only_eqs, both_eqs])

        return cls(
            var_order=var_order,
            inv_var_order=np.argsort(var_order),
            eq_order=eq_order,
            inv_eq_order=np.argsort(eq_order),
            n_static_var=len(static_vars),
            n_pred_only_var=len(pred_only_vars),
            n_mixed_var=len(mixed_vars),
            n_forward_only_var=len(forward_only_vars),
            n_static_eq=len(static_eqs),
            n_lag_only_eq=len(lag_only_eqs),
            n_lead_only_eq=len(lead_only_eqs),
            n_both_eq=len(both_eqs),
            var_has_current=var_has_current,
        )


def linearize_model(
    variables: list[TimeAwareSymbol],
    equations: list[sp.Expr],
    shocks: list[TimeAwareSymbol],
    cache: dict | None = None,
    loglin_variables: list[TimeAwareSymbol] | None = None,
    order: int = 1,
    eq_order: np.ndarray | None = None,
    var_order: np.ndarray | None = None,
) -> tuple[list[TensorVariable], list[TensorVariable], np.ndarray, np.ndarray]:
    r"""
    Compute the log-linearized Jacobian matrices of a DSGE model using pytensor autodiff.

    Builds four Jacobian matrices ``A, B, C, D`` representing the first-order approximation of the model around its
    steady state:

    .. math::
        A \hat{y}_{t-1} + B \hat{y}_t + C \hat{y}_{t+1} + D \varepsilon_t = 0

    Log-linearization applies the chain rule directly: :math:`\partial F / \partial (\log y) =
    (\partial F / \partial y) \cdot y_{ss}`. Each Jacobian is built by symbolic differentiation of the model
    equations, evaluated at the steady state, with the column for every log-linearized variable scaled by its
    steady-state value. Variables not in the loglin set keep their bare derivatives (scale factor one).

    For a log-linearized variable whose steady-state sign is not statically known from the GCN Assumptions block,
    the column scale is guarded as :math:`\mathrm{switch}(y_{ss} > 0,\; y_{ss},\; 1)`. A non-positive steady state
    then gets a level (un-logged) derivative, and :math:`\log` of a non-positive value never enters.

    Parameters
    ----------
    variables : list of TimeAwareSymbol
        Model variables, expressed at time t.
    equations : list of sp.Expr
        Model equations as sympy expressions.
    shocks : list of TimeAwareSymbol
        Exogenous shocks.
    cache : dict, optional
        Sympytensor cache mapping ``(name, assumptions)`` tuples to pytensor nodes, so sympy-to-pytensor conversion
        reuses existing nodes. A fresh cache is created when None. Defaults to None.
    loglin_variables : list of TimeAwareSymbol, optional
        Variables to log-linearize. Every variable is log-linearized when None. Defaults to None.
    order : int, optional
        Order of approximation. Only ``order=1`` is supported. Defaults to 1.
    eq_order : ndarray of int, optional
        Permutation of equation indices placing equations in ``[static | lag-only | lead-only | both]`` order, so the
        structural-zero row blocks of A and C are contiguous. Computed from the equations when None. Defaults to None.
    var_order : ndarray of int, optional
        Permutation of variable indices placing variables in ``[static | predetermined-only | mixed | forward-only]``
        order, so the structural-zero column blocks of A and C are contiguous. Computed from the equations when None.
        Defaults to None.

    Returns
    -------
    jacobians : list of TensorVariable
        Four pytensor matrix graph nodes ``[A, B, C, D]``. Rows follow ``eq_order`` and the variable axis (columns of
        A, B, and C) follows ``var_order``. The columns of D are shocks and carry no permutation.
    ss_input_nodes : list of TensorVariable
        Steady-state variable input nodes needed to evaluate the Jacobians. Parameter nodes are embedded in the graph
        and must be discovered by the caller with ``explicit_graph_inputs``.
    eq_order_out : ndarray of int
        The equation permutation applied, equal to ``eq_order`` when supplied.
    var_order_out : ndarray of int
        The variable permutation applied, equal to ``var_order`` when supplied.
    """
    if order != 1:
        raise NotImplementedError("Only order = 1 linearization is currently implemented.")

    if cache is None:
        cache = {}

    lags, now, leads = make_all_variable_time_combinations(variables)

    if loglin_variables is None:
        loglin_set = set(range(len(variables)))
    else:
        loglin_names = {v.base_name for v in loglin_variables}
        loglin_set = {i for i, v in enumerate(variables) if v.base_name in loglin_names}

    if eq_order is None or var_order is None:
        default_order = DROrder.from_model(variables, equations)
        eq_order = default_order.eq_order if eq_order is None else eq_order
        var_order = default_order.var_order if var_order is None else var_order
    eq_order_local = np.asarray(eq_order, dtype=int)
    var_order_local = np.asarray(var_order, dtype=int)

    # Permuting the equations and variables before differentiation yields matrices in [eq_order, var_order] by
    # construction, with no pytensor-side reshuffling.
    equations_perm = [equations[i] for i in eq_order_local]
    lags_perm = [lags[j] for j in var_order_local]
    now_perm = [now[j] for j in var_order_local]
    leads_perm = [leads[j] for j in var_order_local]

    # A, B, C, and D are derivatives of the same equations and share heavily, so one CSE pass across all four shrinks
    # the graph that pt.grad later replicates.
    A, B, C, D = build_symbolic_jacobians(
        [
            (equations_perm, lags_perm),
            (equations_perm, now_perm),
            (equations_perm, leads_perm),
            (equations_perm, list(shocks)),
        ],
        cache,
        to_ss=True,
        shocks=shocks,
    )

    scale = _log_linear_column_scale(variables, var_order_local, loglin_set, cache)
    A, B, C, D = rewrite_pregrad([A * scale, B * scale, C * scale, D])

    # Downstream solvers consume A, B, C, and D and emit T and R in the permuted variable order. The statespace
    # boundary and ``Model.linearize_model`` apply the inverse permutations before returning matrices to the user.
    ss_pt = [as_tensor(v.to_ss(), cache) for v in variables]
    return [A, B, C, D], ss_pt, eq_order_local, var_order_local


class CompositionDerivatives(NamedTuple):
    """
    Derivatives of the model equations along a linear policy, at the steady state.

    Attributes
    ----------
    jacobian : TensorVariable
        First derivative of the composed residual with respect to :math:`w = (x, u, u')`, of shape ``(n_eq, n_w)``
        with ``n_w = n_state_variables + 2 * n_shocks``.
    hessian : TensorVariable
        Second derivative of the composed residual with respect to :math:`w`, of shape ``(n_eq, n_w, n_w)``.
    ghx : TensorVariable
        Input for the response of every variable to the lagged states, of shape ``(n_variables, n_state_variables)``,
        rows in decision-rule order.
    ghu : TensorVariable
        Input for the response of every variable to the current shocks, of shape ``(n_variables, n_shocks)``, rows
        in decision-rule order.
    ss_inputs : list of TensorVariable
        Steady-state value of every variable, in model order.
    """

    jacobian: TensorVariable
    hessian: TensorVariable
    ghx: TensorVariable
    ghu: TensorVariable
    ss_inputs: list[TensorVariable]


def composition_derivatives(
    variables: list[TimeAwareSymbol],
    equations: list[sp.Expr],
    shocks: list[TimeAwareSymbol],
    dr_order: DROrder,
    cache: dict | None = None,
    loglin_variables: list[TimeAwareSymbol] | None = None,
) -> CompositionDerivatives:
    r"""
    Differentiate the model equations composed with a linear policy, at the steady state.

    The composed residual is

    .. math::

        \Phi(x, u, u') = F\bigl(y_{ss} + S x,\; y_{ss} + g(x, u),\; y_{ss} + g(g_s(x, u), u'),\; u,\; u'\bigr),
        \qquad g(x, u) = g_x x + g_u u,

    where :math:`x` is the lagged state, :math:`u` the current shocks, :math:`u'` next period's shocks, :math:`S`
    places the states among the variables, and :math:`g_s` is the state rows of :math:`g`. A log-linearized variable
    enters as :math:`y_{ss} e^{d}` in place of :math:`y_{ss} + d`. The derivatives are taken with respect to
    :math:`w = (x, u, u')` and evaluated at :math:`w = 0`.

    Parameters
    ----------
    variables : list of TimeAwareSymbol
        Model variables at time t, in model order.
    equations : list of sp.Expr
        Model equations.
    shocks : list of TimeAwareSymbol
        Exogenous shocks.
    dr_order : DROrder
        Decision-rule ordering of ``variables`` and ``equations``.
    cache : dict, optional
        Sympytensor cache shared with the rest of the model's graphs. A fresh cache is created when None. Defaults to
        None.
    loglin_variables : list of TimeAwareSymbol, optional
        Variables requested for log-linearization. Every variable is requested when None. Defaults to None.

    Returns
    -------
    derivatives : CompositionDerivatives
        First and second derivatives of :math:`\Phi`, rows in ``dr_order.eq_order``, and the graph inputs they take.
    """
    if cache is None:
        cache = {}
    if loglin_variables is None:
        loglin_variables = variables

    n_variables, n_shocks, n_states = len(variables), len(shocks), dr_order.n_state_var

    ghx = pt.dmatrix("ghx", shape=(n_variables, n_states))
    ghu = pt.dmatrix("ghu", shape=(n_variables, n_shocks))
    w = pt.dvector("w", shape=(n_states + 2 * n_shocks,))
    x, u, u_next = w[:n_states], w[n_states : n_states + n_shocks], w[n_states + n_shocks :]

    def policy(state, shock):
        return ghx @ state + ghu @ shock

    residuals, ss_inputs = _compose_with_policy(
        variables=variables,
        equations=equations,
        shocks=shocks,
        dr_order=dr_order,
        cache=cache,
        loglin_variables=loglin_variables,
        policy=policy,
        x=x,
        u=u,
        u_next=u_next,
    )

    n_w = w.type.shape[0]
    first = _pushforward_along(residuals, w, pt.eye(n_w))
    second = _pushforward_along(first, w, pt.eye(n_w))

    at_steady_state = {w: pt.zeros(n_w)}
    first, second = rewrite_pregrad(graph_replace([first, second], at_steady_state, strict=False))
    return CompositionDerivatives(
        jacobian=first.T, hessian=second.transpose(2, 1, 0), ghx=ghx, ghu=ghu, ss_inputs=ss_inputs
    )


class ThirdOrderCompositionDerivatives(NamedTuple):
    """
    Third derivatives of the model equations along a second-order policy, at the steady state.

    Attributes
    ----------
    third : TensorVariable
        Third derivative of the composed residual, of shape ``(n_eq, n_x + n_u, n_w, n_w)``. The first derivative
        axis runs over :math:`(x, u)` only, and the other two over :math:`w = (x, u, u', s)`, with
        ``n_w = n_state_variables + 2 * n_shocks + 1``.
    ghx, ghu : TensorVariable
        Inputs for the first-order policy, as in :class:`CompositionDerivatives`.
    ghxx, ghxu, ghuu : TensorVariable
        Inputs for the second-order policy, of shapes ``(n_variables, n_state_variables, n_state_variables)``,
        ``(n_variables, n_state_variables, n_shocks)`` and ``(n_variables, n_shocks, n_shocks)``, rows in
        decision-rule order.
    ghs2 : TensorVariable
        Input for the risk correction, of shape ``(n_variables,)``, in decision-rule order.
    ss_inputs : list of TensorVariable
        Steady-state value of every variable, in model order.
    """

    third: TensorVariable
    ghx: TensorVariable
    ghu: TensorVariable
    ghxx: TensorVariable
    ghxu: TensorVariable
    ghuu: TensorVariable
    ghs2: TensorVariable
    ss_inputs: list[TensorVariable]


def third_order_composition_derivatives(
    variables: list[TimeAwareSymbol],
    equations: list[sp.Expr],
    shocks: list[TimeAwareSymbol],
    dr_order: DROrder,
    cache: dict | None = None,
    loglin_variables: list[TimeAwareSymbol] | None = None,
) -> ThirdOrderCompositionDerivatives:
    r"""
    Differentiate the model equations composed with a second-order policy three times, at the steady state.

    The composed residual is that of :func:`composition_derivatives` with the policy

    .. math::

        g(x, u, s) = g_x x + g_u u + \tfrac{1}{2} g_{xx} (x \otimes x) + g_{xu} (x \otimes u)
        + \tfrac{1}{2} g_{uu} (u \otimes u) + \tfrac{1}{2} g_{\sigma\sigma} s^2

    at t and :math:`g(g_s(x, u, s), u', s)` at t+1, differentiated with respect to :math:`w = (x, u, u', s)`. The
    perturbation parameter :math:`s` enters only through :math:`s^2`, so the derivatives along it carry the risk
    correction into the third-order terms.

    Parameters
    ----------
    variables : list of TimeAwareSymbol
        Model variables at time t, in model order.
    equations : list of sp.Expr
        Model equations.
    shocks : list of TimeAwareSymbol
        Exogenous shocks.
    dr_order : DROrder
        Decision-rule ordering of ``variables`` and ``equations``.
    cache : dict, optional
        Sympytensor cache shared with the rest of the model's graphs. A fresh cache is created when None. Defaults to
        None.
    loglin_variables : list of TimeAwareSymbol, optional
        Variables requested for log-linearization. Every variable is requested when None. Defaults to None.

    Returns
    -------
    derivatives : ThirdOrderCompositionDerivatives
        Third derivatives of the composed residual, rows in ``dr_order.eq_order``, and the graph inputs they take.
    """
    if cache is None:
        cache = {}
    if loglin_variables is None:
        loglin_variables = variables

    n_variables, n_shocks, n_states = len(variables), len(shocks), dr_order.n_state_var

    ghx = pt.dmatrix("ghx", shape=(n_variables, n_states))
    ghu = pt.dmatrix("ghu", shape=(n_variables, n_shocks))
    ghxx = pt.dtensor3("ghxx", shape=(n_variables, n_states, n_states))
    ghxu = pt.dtensor3("ghxu", shape=(n_variables, n_states, n_shocks))
    ghuu = pt.dtensor3("ghuu", shape=(n_variables, n_shocks, n_shocks))
    ghs2 = pt.dvector("ghs2", shape=(n_variables,))

    n_w = n_states + 2 * n_shocks + 1
    w = pt.dvector("w", shape=(n_w,))
    x, u = w[:n_states], w[n_states : n_states + n_shocks]
    u_next, s = w[n_states + n_shocks : -1], w[-1]

    def policy(state, shock):
        return (
            ghx @ state
            + ghu @ shock
            + 0.5 * (ghxx @ state) @ state
            + (ghxu @ shock) @ state
            + 0.5 * (ghuu @ shock) @ shock
            + 0.5 * ghs2 * s**2
        )

    residuals, ss_inputs = _compose_with_policy(
        variables=variables,
        equations=equations,
        shocks=shocks,
        dr_order=dr_order,
        cache=cache,
        loglin_variables=loglin_variables,
        policy=policy,
        x=x,
        u=u,
        u_next=u_next,
    )

    # Every third-order coefficient has at least one index in (x, u), so the last pushforward runs along those only.
    basis = pt.eye(n_w)
    first = _pushforward_along(residuals, w, basis)
    second = _pushforward_along(first, w, basis)
    third = _pushforward_along(second, w, basis[: n_states + n_shocks])

    third = rewrite_pregrad(graph_replace(third, {w: pt.zeros(n_w)}, strict=False))
    return ThirdOrderCompositionDerivatives(
        third=third.transpose(3, 0, 1, 2),
        ghx=ghx,
        ghu=ghu,
        ghxx=ghxx,
        ghxu=ghxu,
        ghuu=ghuu,
        ghs2=ghs2,
        ss_inputs=ss_inputs,
    )


def _compose_with_policy(
    variables: list[TimeAwareSymbol],
    equations: list[sp.Expr],
    shocks: list[TimeAwareSymbol],
    dr_order: DROrder,
    cache: dict,
    loglin_variables: list[TimeAwareSymbol],
    policy: Callable[[TensorVariable, TensorVariable], TensorVariable],
    x: TensorVariable,
    u: TensorVariable,
    u_next: TensorVariable,
) -> tuple[TensorVariable, list[TensorVariable]]:
    """
    Substitute a policy for every time-indexed variable in the model equations.

    ``policy(state, shock)`` returns the deviation of every variable from steady state, in decision-rule order.

    Returns
    -------
    residuals : TensorVariable
        Model residuals along the policy, in ``dr_order.eq_order``.
    ss_inputs : list of TensorVariable
        Steady-state value of every variable, in model order.
    """
    n_variables = len(variables)
    state_columns = dr_order.var_order[dr_order.lag_positions]

    deviation_t = policy(x, u)[dr_order.inv_var_order]
    deviation_tp1 = policy(deviation_t[state_columns], u_next)[dr_order.inv_var_order]
    deviation_tm1 = pt.set_subtensor(pt.zeros(n_variables)[state_columns], x)

    requested = {variable.base_name for variable in loglin_variables}
    ss_inputs = [as_tensor(variable.to_ss(), cache) for variable in variables]
    equations_pt = [as_tensor(equation, cache) for equation in equations]

    replacements = {}
    lags, now, leads = make_all_variable_time_combinations(variables)
    for i, variable in enumerate(variables):
        treatment = _log_linear_treatment(variable, requested=variable.base_name in requested)
        for symbol, deviation in ((lags[i], deviation_tm1[i]), (now[i], deviation_t[i]), (leads[i], deviation_tp1[i])):
            key = make_cache_key(symbol.name, cls=TimeAwareSymbol)
            if key in cache:
                replacements[cache[key]] = _level(ss_inputs[i], deviation, treatment)
    shock_leads = [shock.step_forward() for shock in shocks]
    for j, (shock, shock_lead) in enumerate(zip(shocks, shock_leads, strict=True)):
        for symbol, value in ((shock, u[j]), (shock_lead, u_next[j])):
            key = make_cache_key(symbol.name, cls=TimeAwareSymbol)
            if key in cache:
                replacements[cache[key]] = value

    residuals = rewrite_pregrad(graph_replace(pt.stack(equations_pt)[dr_order.eq_order], replacements, strict=False))

    time_indexed_names = {symbol.name for symbol in (*lags, *now, *leads, *shocks, *shock_leads)}
    unreplaced = sorted(node.name for node in explicit_graph_inputs([residuals]) if node.name in time_indexed_names)
    if unreplaced:
        raise ValueError(f"Time-indexed symbols were not replaced by the policy: {unreplaced}")

    return residuals, ss_inputs


def _pushforward_along(expression: TensorVariable, w: TensorVariable, directions: TensorVariable) -> TensorVariable:
    """Differentiate ``expression`` along each row of ``directions``, stacking the results on a new leading axis."""
    # An expression that does not depend on w has a zero derivative, which pushforward rejects as disconnected.
    if w not in ancestors([expression]):
        return pt.zeros((directions.shape[0], *expression.shape))

    # w is short, so pushing forward along each unit direction is far cheaper than pulling back every residual. The
    # directions stay on the leading axis until the graph is rewritten, because a transpose applied earlier is pushed
    # down to every leaf by the rewrites, multiplying the DimShuffle nodes.
    tangent = w.type("tangent")
    return rewrite_pregrad(vectorize_graph(pushforward(expression, w, tangent), replace={tangent: directions}))


def _level(
    ss_value: TensorVariable, deviation: TensorVariable, treatment: Literal["level", "log", "by_sign"]
) -> TensorVariable:
    in_levels = ss_value + deviation
    if treatment == "level":
        return in_levels
    in_logs = ss_value * pt.exp(deviation)
    if treatment == "log":
        return in_logs
    return pt.switch(ss_value > 0, in_logs, in_levels)


def _log_linear_column_scale(
    variables: list[TimeAwareSymbol],
    var_order: np.ndarray,
    loglin_set: set[int],
    cache: dict,
) -> TensorVariable:
    """
    Build the per-column chain-rule factor, in ``var_order``, that turns level derivatives into log-linear ones.

    The factor is 1 for level variables (outside ``loglin_set``, or declared negative), the steady-state value for
    declared-positive variables, and a sign-guarded switch otherwise.
    """
    column_scale = []
    for j in var_order:
        ss_node = as_tensor(variables[j].to_ss(), cache)
        treatment = _log_linear_treatment(variables[j], requested=j in loglin_set)
        if treatment == "level":
            column_scale.append(pt.ones(()))
        elif treatment == "log":
            column_scale.append(ss_node)
        else:
            column_scale.append(pt.switch(ss_node > 0, ss_node, pt.ones(())))
    return pt.stack(column_scale)


def _log_linear_treatment(variable: TimeAwareSymbol, requested: bool) -> Literal["level", "log", "by_sign"]:
    """Classify a variable as kept in levels, log-linearized, or log-linearized only when its steady state is > 0."""
    assumptions = variable.assumptions0
    if not requested or assumptions.get("negative", False):
        return "level"
    if assumptions.get("positive", False):
        return "log"
    return "by_sign"


def log_linearized_mask(
    variables: list[TimeAwareSymbol],
    loglin_variables: list[TimeAwareSymbol],
    steady_state: np.ndarray,
) -> np.ndarray:
    """
    Return which variables :func:`linearize_model` log-linearizes at a given steady state.

    Parameters
    ----------
    variables : list of TimeAwareSymbol
        Model variables, in model order.
    loglin_variables : list of TimeAwareSymbol
        Variables requested for log-linearization.
    steady_state : ndarray
        Steady-state value of every variable, in model order.

    Returns
    -------
    mask : ndarray of bool
        True for each variable whose Jacobian columns are scaled by its steady state.
    """
    requested = {variable.base_name for variable in loglin_variables}
    treatments = [_log_linear_treatment(variable, requested=variable.base_name in requested) for variable in variables]
    return np.array(
        [
            treatment == "log" or (treatment == "by_sign" and value > 0)
            for treatment, value in zip(treatments, steady_state, strict=True)
        ],
        dtype=bool,
    )


def make_not_loglin_flags(
    variables: list[TimeAwareSymbol],
    calibrated_params: list[sp.Symbol],
    steady_state: SymbolDictionary[str, float],
    log_linearize: bool = True,
    not_loglin_variables: list[str] | None = None,
    loglin_negative_ss: bool = False,
    verbose: bool = True,
) -> np.ndarray:
    """
    Determine which variables should not be log-linearized.

    A variable is excluded from log-linearization when it is listed in ``not_loglin_variables``, when its steady-state
    value is near zero, or when its steady-state value is negative and ``loglin_negative_ss`` is False.

    Parameters
    ----------
    variables : list of TimeAwareSymbol
        Model variables.
    calibrated_params : list of sp.Symbol
        Calibrated parameters that also appear in the steady-state vector.
    steady_state : SymbolDictionary
        Steady-state values, keyed by variable name.
    log_linearize : bool, optional
        When False, no variable is log-linearized and the flags are all ones. Defaults to True.
    not_loglin_variables : list of str, optional
        Variable names the user excludes from log-linearization. Defaults to None.
    loglin_negative_ss : bool, optional
        Log-linearize variables with negative steady-state values. Defaults to False.
    verbose : bool, optional
        Log a warning naming each excluded variable. Defaults to True.

    Returns
    -------
    flags : ndarray
        Array of length ``len(variables) + len(calibrated_params)``. An entry is 1 when the variable should not be
        log-linearized and 0 otherwise.
    """
    if not_loglin_variables is None:
        not_loglin_variables = []
    if not log_linearize:
        return np.ones(len(variables) + len(calibrated_params))

    vars_and_calibrated = variables + calibrated_params
    var_names = [get_name(x, base_name=True) for x in vars_and_calibrated]
    unknown = set(not_loglin_variables) - set(var_names)

    if unknown:
        raise ValueError(
            f"The following variables were requested not to be log-linearized, but are unknown to the model: "
            f"{', '.join(unknown)}"
        )

    if verbose and not_loglin_variables:
        _log.warning(
            f"The following variables will not be log-linearized at the user's request: {not_loglin_variables}"
        )

    flags = np.array([name in not_loglin_variables for name in var_names], dtype=float)

    ss_values = np.array(list(steady_state.values()))
    ss_near_zero = np.abs(ss_values) < _FLOAT_ZERO_TOL
    ss_negative = ss_values < 0.0

    if np.any(ss_near_zero):
        zero_vars = [vars_and_calibrated[i] for i in np.flatnonzero(ss_near_zero)]
        if verbose:
            _log.warning(
                f"The following variables had steady-state values close to zero and will not be log-linearized:"
                f"{[get_name(x) for x in zero_vars]}"
            )
        flags[ss_near_zero] = 1

    if np.any(ss_negative) and not loglin_negative_ss:
        neg_vars = [vars_and_calibrated[i] for i in np.flatnonzero(ss_negative)]
        if verbose:
            _log.warning(
                f"The following variables had negative steady-state values and will not be log-linearized:"
                f"{[get_name(x) for x in neg_vars]}"
            )
        flags[ss_negative] = 1

    return flags


def residual_norms(
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    Q: np.ndarray,
    P: np.ndarray,
    A_prime: np.ndarray,
    R_prime: np.ndarray,
    S_prime: np.ndarray,
) -> tuple[float, float]:
    """
    Compute the norm of the deterministic and stochastic residuals of a solved perturbation system.

    Parameters
    ----------
    B, C, D : ndarray
        Jacobian matrices of the linearized system.
    Q, P : ndarray
        Shock-response and transition sub-matrices of the state variables.
    A_prime, R_prime, S_prime : ndarray
        Sub-matrices from :func:`statespace_to_gEcon_representation`.

    Returns
    -------
    norm_deterministic : float
        Frobenius norm of the deterministic residual.
    norm_stochastic : float
        Frobenius norm of the stochastic residual.
    """
    norm_deterministic = linalg.norm(A_prime + B @ R_prime + C @ R_prime @ P)
    norm_stochastic = linalg.norm(B @ S_prime + C @ R_prime @ Q + D)
    return norm_deterministic, norm_stochastic


def statespace_to_gEcon_representation(
    A: np.ndarray,
    T: np.ndarray,
    R: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Decompose the state space solution into the state and jumper partition used by gEcon.

    A variable is a state when its column of ``T`` has at least one entry of at least ``tol`` in absolute value.
    Entries of ``T`` and ``R`` below ``tol`` in absolute value are set to zero before partitioning.

    Parameters
    ----------
    A : ndarray
        Jacobian of the system with respect to variables at t-1.
    T : ndarray
        Transition matrix.
    R : ndarray
        Selection matrix.
    tol : float
        Threshold for identifying state variables and for zeroing small entries.

    Returns
    -------
    P : ndarray
        State-to-state transition sub-matrix.
    Q : ndarray
        State shock-response sub-matrix.
    R : ndarray
        Jumper-to-state mapping sub-matrix.
    S : ndarray
        Jumper shock-response sub-matrix.
    A_prime : ndarray
        ``A`` restricted to state-variable columns.
    R_prime : ndarray
        Transition matrix restricted to state-variable columns.
    S_prime : ndarray
        Selection matrix for all variables.
    """
    n_vars = T.shape[1]

    column_max = np.abs(T).max(axis=0)
    state_var_mask = column_max >= tol

    T_thresholded = T.copy()
    T_thresholded[np.abs(T_thresholded) < tol] = 0
    R_thresholded = R[:n_vars, :].copy()
    R_thresholded[np.abs(R_thresholded) < tol] = 0

    P = T_thresholded[state_var_mask, :][:, state_var_mask]
    Q = R_thresholded[state_var_mask, :]
    R_out = T_thresholded[~state_var_mask, :][:, state_var_mask]
    S = R_thresholded[~state_var_mask, :]

    A_prime = A[:, state_var_mask]
    R_prime = T_thresholded[:, state_var_mask]
    S_prime = R_thresholded

    return P, Q, R_out, S, A_prime, R_prime, S_prime


def check_perturbation_solution(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    T: np.ndarray,
    R: np.ndarray,
    tol: float = 1e-8,
) -> None:
    """
    Log the residual norms of a solved perturbation system.

    Parameters
    ----------
    A, B, C, D : ndarray
        Jacobian matrices of the linearized system.
    T : ndarray
        Transition matrix.
    R : ndarray
        Selection matrix.
    tol : float, optional
        Threshold for identifying state variables. Defaults to 1e-8.
    """
    P, Q, _, _S, A_prime, R_prime, S_prime = statespace_to_gEcon_representation(A, T, R, tol)
    norm_det, norm_stoch = residual_norms(B, C, D, Q, P, A_prime, R_prime, S_prime)
    _log.info(f"Norm of deterministic part: {norm_det:0.9f}")
    _log.info(f"Norm of stochastic part:    {norm_stoch:0.9f}")


def compute_bk_eigenvalues(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    tol: float = 1e-8,
    mode: str | Mode | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Compute the generalized eigenvalues of the linearized DSGE system for the Blanchard-Kahn check.

    Compiles and evaluates the graph of :func:`compute_bk_eigenvalues_pt` with
    :func:`~gEconpy.pytensorf.compile.compile_pytensor_function`, so the two functions share one implementation. Lead
    columns that are nonzero but empty after rescaling contribute no eigenvalue.

    Parameters
    ----------
    A, B, C, D : ndarray
        Jacobian matrices of the linearized DSGE system.
    tol : float, optional
        Relative threshold. Each equation is first rescaled to unit size, then a column of ``C`` whose absolute
        sum falls below ``tol`` counts as empty, and a QZ denominator ``beta`` below ``tol`` marks an infinite
        eigenvalue. Defaults to 1e-8.
    mode : str or Mode, optional
        PyTensor compilation mode. Defaults to None, PyTensor's default mode.

    Returns
    -------
    eigvals_real : ndarray
        Real parts of the ``n_variables + n_lead_columns`` eigenvalues, sorted by modulus. Infinite eigenvalues have a
        real part of ``inf``.
    eigvals_imag : ndarray
        Imaginary parts of the eigenvalues, sorted by modulus.
    n_lead_columns : int
        Number of columns of the rescaled ``C`` whose absolute sum exceeds ``tol``, the variables entering at ``t+1``
        at these parameter values. It is smaller than :attr:`~gEconpy.model.model.Model.n_forward` when every
        coefficient on some lead variable vanishes at the current parameterization.
    """
    lead_var_idx = np.flatnonzero(np.abs(C).sum(axis=0) > 0)
    inputs = [pt.tensor(name, dtype=M.dtype, shape=M.shape) for name, M in zip("ABCD", (A, B, C, D), strict=True)]
    outputs = compute_bk_eigenvalues_pt(*inputs, lead_var_idx=lead_var_idx, tol=tol)

    f = compile_pytensor_function(inputs, outputs, mode=mode)
    eigvals_real, eigvals_imag, n_lead_columns = f(A, B, C, D)

    # Each lead column that is empty at these values pads the pencil with a zero eigenvalue, which sorts first.
    n_padding = lead_var_idx.size - int(n_lead_columns)
    return eigvals_real[n_padding:], eigvals_imag[n_padding:], int(n_lead_columns)


def compute_bk_eigenvalues_pt(
    A: TensorVariable,
    B: TensorVariable,
    C: TensorVariable,
    _D: TensorVariable,
    lead_var_idx: np.ndarray,
    tol: float = _FLOAT_ZERO_TOL,
) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
    r"""
    Compute the generalized eigenvalues of the linearized DSGE system symbolically for the Blanchard-Kahn check.

    Builds the Sims (2002) augmented pencil :math:`(G_0, \Gamma_1)` and computes its eigenvalues by QZ decomposition
    with :func:`~gEconpy.pytensorf.generalized_eig.generalized_eig`, so they are differentiable with respect to the
    input matrices. Each equation is first divided by a power of two near the largest absolute entry of its rows of
    ``A``, ``B`` and ``C``, as in :func:`~gEconpy.solvers.gensys.gensys`.

    Parameters
    ----------
    A, B, C, _D : TensorVariable
        Jacobian matrices of the linearized DSGE system. ``_D`` is unused.
    lead_var_idx : ndarray of int
        Column indices of the variables that can enter at ``t+1``. Must be known at graph-build time. A column whose
        rescaled absolute sum is at most ``tol`` at the current values is dropped from the pencil, and its place is
        taken by a zero eigenvalue so the output shape is static.
    tol : float, optional
        Threshold for empty lead columns, and the modulus of the QZ denominator ``beta`` at or below which an
        eigenvalue counts as infinite. Defaults to 1e-8.

    Returns
    -------
    eigvals_real : TensorVariable
        Real parts of the eigenvalues, sorted by modulus. Infinite eigenvalues have a real part of ``inf``.
    eigvals_imag : TensorVariable
        Imaginary parts of the eigenvalues, sorted by modulus.
    n_lead_columns : TensorVariable
        Integer scalar, the number of columns in ``lead_var_idx`` that are nonzero at the current values.
    """
    lead_var_idx = np.asarray(lead_var_idx)
    n_vars = A.type.shape[0]
    if n_vars is None:
        raise ValueError("A must have a known static shape for symbolic BK eigenvalue computation.")
    n_leads = len(lead_var_idx)

    row_max = pt.abs(pt.horizontal_stack(A, B, C)).max(axis=1, keepdims=True)
    has_entries = row_max > 0
    row_scale = pt.switch(has_entries, 2.0 ** -pt.ceil(pt.log2(pt.switch(has_entries, row_max, 1.0))), 1.0)
    A, B, C = A * row_scale, B * row_scale, C * row_scale

    C_leads = C[:, lead_var_idx]
    active = (pt.abs(C_leads).sum(axis=0) > tol).astype(A.dtype)
    lead_selector = pt.eye(n_vars)[lead_var_idx]
    Z_leads = pt.zeros((n_leads, n_vars))

    # An inactive lead keeps an auxiliary row and column, but as a decoupled block with G0 = 1 and Gamma_1 = 0, whose
    # eigenvalue is zero.
    G0 = -pt.vertical_stack(
        pt.horizontal_stack(B, C_leads * active),
        pt.horizontal_stack(-lead_selector * active[:, None], -pt.diag(1 - active)),
    )
    Gamma_1 = pt.vertical_stack(
        pt.horizontal_stack(A, Z_leads.T),
        pt.horizontal_stack(Z_leads, pt.diag(active)),
    )

    eigvals_real, eigvals_imag = generalized_eig(Gamma_1, G0, tol=tol)
    return eigvals_real, eigvals_imag, active.sum().astype("int64")


def check_bk_condition(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    tol: float = 1e-8,
    verbose: bool = True,
    on_failure: Literal["raise", "ignore"] = "ignore",
    return_value: Literal["dataframe", "bool", None] = "dataframe",
    mode: str | Mode | None = None,
) -> bool | pd.DataFrame | None:
    r"""
    Check the Blanchard-Kahn condition of the linearized system.

    Computes the generalized eigenvalues of the system in the Sims (2002) [1]_ form. Per Blanchard and Kahn
    (1980) [2]_, a unique stable solution exists when the number of unstable eigenvalues (modulus greater than one)
    equals the number of forward-looking variables.

    Parameters
    ----------
    A, B, C, D : ndarray
        Jacobian matrices of the linearized DSGE system, evaluated at the steady state.
    tol : float, optional
        Threshold below which numerical values count as zero. Defaults to 1e-8.
    verbose : bool, optional
        Log the result. Defaults to True.
    on_failure : str, optional
        One of ``'raise'`` or ``'ignore'``. Action to take when the condition is not satisfied. Defaults to
        ``'ignore'``.
    return_value : str or None, optional
        One of ``'dataframe'``, ``'bool'``, or None. Selects what to return. Defaults to ``'dataframe'``.
    mode : str or Mode, optional
        PyTensor compilation mode for the eigenvalue computation. Defaults to None, PyTensor's default mode.

    Returns
    -------
    result : DataFrame, bool, or None
        With ``'dataframe'``, a DataFrame with columns ``Modulus``, ``Real``, and ``Imaginary``. With ``'bool'``, True
        when the Blanchard-Kahn condition is satisfied. With None, nothing.

    References
    ----------
    .. [1] Sims, Christopher A. "Solving linear rational expectations models."
       *Computational Economics* 20.1-2 (2002): 1-20.
    .. [2] Blanchard, O.J. and Kahn, C.M. "The solution of linear difference models under
       rational expectations." *Econometrica* 48.5 (1980): 1305-1311.
    """
    if return_value not in ["dataframe", "bool", None]:
        raise ValueError(f'Unknown return_value "{return_value}". Pass "dataframe", "bool", or None.')

    eigvals_real, eigvals_imag, n_lead_columns = compute_bk_eigenvalues(A, B, C, D, tol=tol, mode=mode)
    modulus = np.sqrt(eigvals_real**2 + eigvals_imag**2)
    n_unstable = int((modulus > 1).sum())
    satisfied = bool(n_lead_columns == n_unstable)

    counts = (
        f"{n_unstable} eigenvalues outside the unit circle against {n_lead_columns} forward-looking variables "
        f"(columns of the lead Jacobian that are nonzero at these parameters)"
    )

    if satisfied:
        message = f"Blanchard-Kahn condition satisfied: {counts}."
    else:
        consequence = "no stable solution" if n_unstable > n_lead_columns else "no unique solution"
        message = f"Blanchard-Kahn condition NOT satisfied: {counts}. The model has {consequence}."

    if not satisfied and on_failure == "raise":
        raise ValueError(message)

    if verbose:
        _log.info(message)

    if return_value is None:
        return None
    if return_value == "dataframe":
        return pd.DataFrame({"Modulus": modulus, "Real": eigvals_real, "Imaginary": eigvals_imag})
    return satisfied


def check_bk_condition_pt(
    A: TensorVariable,
    B: TensorVariable,
    C: TensorVariable,
    D: TensorVariable,
    lead_var_idx: np.ndarray,
) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
    r"""
    Check the Blanchard-Kahn condition symbolically.

    Parameters
    ----------
    A, B, C, D : TensorVariable
        Jacobian matrices of the linearized DSGE system.
    lead_var_idx : ndarray of int
        Column indices of the variables that can enter at ``t+1``. Must be known at graph-build time.

    Returns
    -------
    bk_satisfied : TensorVariable
        Boolean scalar, True when the Blanchard-Kahn condition is satisfied.
    n_forward : TensorVariable
        Integer scalar, the number of columns in ``lead_var_idx`` that are nonzero at the current values.
    n_unstable : TensorVariable
        Integer scalar, the number of eigenvalues with modulus greater than one.
    """
    eigvals_real, eigvals_imag, n_forward = compute_bk_eigenvalues_pt(A, B, C, D, lead_var_idx)

    # The BK check is a step function with zero gradient, so detaching the eigenvalues keeps the GeneralizedEig
    # pullback, which is only first-order differentiable, out of the Hessian graph.
    eigvals_real = disconnected_grad(eigvals_real)
    eigvals_imag = disconnected_grad(eigvals_imag)

    modulus = pt.sqrt(eigvals_real**2 + eigvals_imag**2)
    n_unstable = (modulus > 1).sum()
    bk_satisfied = pt.eq(n_forward, n_unstable)

    return bk_satisfied, n_forward, n_unstable
