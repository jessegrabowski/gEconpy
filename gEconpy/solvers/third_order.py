from typing import NamedTuple

import pytensor.tensor as pt

from pytensor.graph import vectorize_graph
from pytensor.graph.replace import graph_replace
from pytensor.tensor import TensorVariable

from gEconpy.model.perturbation import DROrder
from gEconpy.solvers.second_order import _unfold
from gEconpy.solvers.stein import AdjointMethod, solve_generalized_sylvester


class ThirdOrderTerms(NamedTuple):
    r"""
    Third-order coefficients of the decision rule, rows in decision-rule order.

    The third-order terms of the decision rule are

    .. math::

        \tfrac{1}{6} g_{xxx} (\hat{y}^s \otimes \hat{y}^s \otimes \hat{y}^s)
        + \tfrac{1}{2} g_{xxu} (\hat{y}^s \otimes \hat{y}^s \otimes \varepsilon)
        + \tfrac{1}{2} g_{xuu} (\hat{y}^s \otimes \varepsilon \otimes \varepsilon)
        + \tfrac{1}{6} g_{uuu} (\varepsilon \otimes \varepsilon \otimes \varepsilon)
        + \tfrac{1}{2} g_{x\sigma\sigma} \hat{y}^s + \tfrac{1}{2} g_{u\sigma\sigma} \varepsilon,

    where :math:`\hat{y}^s` is the lagged state block, and :math:`g_{x\sigma\sigma}` and :math:`g_{u\sigma\sigma}` are
    linear in the shock covariance :math:`\Sigma`.

    Attributes
    ----------
    ghxxx : TensorVariable
        Third derivative with respect to the states, of shape ``(n_variables, n_states, n_states, n_states)``.
    ghxxu : TensorVariable
        Of shape ``(n_variables, n_states, n_states, n_shocks)``.
    ghxuu : TensorVariable
        Of shape ``(n_variables, n_states, n_shocks, n_shocks)``.
    ghuuu : TensorVariable
        Of shape ``(n_variables, n_shocks, n_shocks, n_shocks)``.
    ghxss_operator : TensorVariable
        Tensor of shape ``(n_variables, n_states, n_shocks ** 2)`` mapping :math:`\operatorname{vec}(\Sigma)` to
        :math:`g_{x\sigma\sigma}`.
    ghuss_operator : TensorVariable
        Tensor of shape ``(n_variables, n_shocks, n_shocks ** 2)`` mapping :math:`\operatorname{vec}(\Sigma)` to
        :math:`g_{u\sigma\sigma}`.
    """

    ghxxx: TensorVariable
    ghxxu: TensorVariable
    ghxuu: TensorVariable
    ghuuu: TensorVariable
    ghxss_operator: TensorVariable
    ghuss_operator: TensorVariable


def solve_third_order(
    jacobians: list[TensorVariable],
    composition_third: TensorVariable,
    ghs2: TensorVariable,
    ghx: TensorVariable,
    ghu: TensorVariable,
    ghs2_operator: TensorVariable,
    dr_order: DROrder,
    method: AdjointMethod = "doubling",
) -> ThirdOrderTerms:
    r"""
    Build the third-order perturbation solution as a graph.

    Parameters
    ----------
    jacobians : list of TensorVariable
        Jacobians ``[A, B, C, D]`` of the model, as in :func:`~gEconpy.solvers.second_order.solve_second_order`.
    composition_third : TensorVariable
        Third derivatives of the model composed with the second-order policy, from
        :func:`~gEconpy.model.perturbation.third_order_composition_derivatives`, with the same log-linearization as
        ``jacobians``.
    ghs2 : TensorVariable
        The risk-correction input of ``composition_third``. The derivatives along the perturbation parameter are
        linear in it, and it is replaced by each column of ``ghs2_operator`` to build the covariance operators.
    ghx : TensorVariable
        First-order response of every variable to the lagged states, of shape ``(n_variables, n_states)``, rows in
        decision-rule order.
    ghu : TensorVariable
        First-order response of every variable to the shocks, of shape ``(n_variables, n_shocks)``, rows in
        decision-rule order.
    ghs2_operator : TensorVariable
        Second-order risk-correction operator, of shape ``(n_variables, n_shocks ** 2)``.
    dr_order : DROrder
        Decision-rule ordering of the model.
    method : {"doubling", "qz", "sylvester", "direct"}, optional
        Method for the generalized Sylvester equations that determine ``ghxxx`` and ``ghxss_operator``, as in
        :func:`~gEconpy.solvers.stein.solve_generalized_sylvester`. Defaults to ``"doubling"``.

    Returns
    -------
    terms : ThirdOrderTerms
        Third-order coefficients of the decision rule.
    """
    _, jacobian_now, jacobian_lead, _ = jacobians
    lags, leads = dr_order.lag_positions, dr_order.lead_positions
    n_variables = jacobian_now.shape[0]
    n_states, n_shocks = len(lags), ghu.shape[1]
    n_shock_pairs = n_shocks * n_shocks

    gx, gu = ghx[lags], ghu[lags]
    lead_block = jacobian_lead[:, leads]

    A = pt.inc_subtensor(jacobian_now[:, lags], lead_block @ ghx[leads])
    B = pt.set_subtensor(pt.zeros((n_variables, n_variables))[:, leads], lead_block)

    states = slice(0, n_states)
    shocks = slice(n_states, n_states + n_shocks)
    next_shocks = slice(n_states + n_shocks, n_states + 2 * n_shocks)

    # Only the sigma-sigma entries depend on ghs2, so it is zeroed in the copy that every other entry is read from.
    psi_ss = composition_third[:, :, -1, -1]
    composition_third = graph_replace(composition_third, {ghs2: pt.zeros(ghs2.type.shape)}, strict=False)

    psi_xxx = composition_third[:, states, states, states]
    ghxxx = solve_generalized_sylvester(
        A=A, B=B, K=pt.linalg.kron(pt.linalg.kron(gx, gx), gx), D=-_unfold(psi_xxx), method=method
    ).reshape(psi_xxx.shape)

    B_ghxxx = pt.tensordot(B, ghxxx, axes=1)

    def solve_with_ghxxx(rhs, first, second, third):
        rhs = rhs + pt.einsum("nabc,ai,bj,ck->nijk", B_ghxxx, first, second, third)
        return pt.linalg.solve(A, -_unfold(rhs)).reshape(rhs.shape)

    ghxxu = solve_with_ghxxx(composition_third[:, states, states, shocks], gx, gx, gu)
    ghxuu = solve_with_ghxxx(composition_third[:, states, shocks, shocks], gx, gu, gu)
    ghuuu = solve_with_ghxxx(composition_third[:, shocks, shocks, shocks], gu, gu, gu)

    # The sigma-sigma rows hold Psi_ss, linear in ghs2, plus Psi_u'u' : Sigma. Evaluating the first at each column of
    # ghs2_operator and folding the shock pair of the second gives both as operators on vec(Sigma).
    psi_ss = vectorize_graph(psi_ss, replace={ghs2: ghs2_operator.T}).transpose(1, 2, 0)
    psi_next_shocks = composition_third[:, :, next_shocks, next_shocks]
    rhs_ss = psi_ss + psi_next_shocks.reshape((*psi_next_shocks.shape[:2], n_shock_pairs))

    # Next period's g_xuu (x) u' (x) u' survives the expectation over u' as g_xuu (x) vec(Sigma).
    B_ghxuu = pt.tensordot(B, ghxuu, axes=1).reshape((n_variables, n_states, n_shock_pairs))

    # Each column of vec(Sigma) is its own Sylvester equation A X + B X gx = D, so one solve is batched over them.
    rhs_xss = rhs_ss[:, states] + pt.einsum("nak,ai->nik", B_ghxuu, gx)
    rhs_by_pair = rhs_xss.transpose(2, 0, 1)
    pair_rhs = pt.dmatrix("pair_rhs", shape=rhs_by_pair.type.shape[1:])
    pair_solution = solve_generalized_sylvester(A=A, B=B, K=gx, D=-pair_rhs, method=method)
    ghxss_operator = vectorize_graph(pair_solution, replace={pair_rhs: rhs_by_pair}).transpose(1, 2, 0)

    B_ghxss = pt.tensordot(B, ghxss_operator, axes=1)
    rhs_uss = rhs_ss[:, shocks] + pt.einsum("nak,ai->nik", B_ghxuu + B_ghxss, gu)
    ghuss_operator = pt.linalg.solve(A, -_unfold(rhs_uss)).reshape(rhs_uss.shape)

    return ThirdOrderTerms(
        ghxxx=ghxxx,
        ghxxu=ghxxu,
        ghxuu=ghxuu,
        ghuuu=ghuuu,
        ghxss_operator=ghxss_operator,
        ghuss_operator=ghuss_operator,
    )
