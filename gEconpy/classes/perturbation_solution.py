from dataclasses import dataclass, fields

import numpy as np

from pytensor.tensor.variable import TensorVariable

from gEconpy.model.perturbation import DROrder


@dataclass(frozen=True, eq=False)
class FirstOrderPerturbationSolution:
    """
    First-order perturbation solution of a DSGE model.

    The policy function is stored as Dynare stores it, with rows in decision-rule order and only the state columns
    of the transition matrix. :attr:`T` and :attr:`R` rebuild the full matrices in model order.

    Attributes
    ----------
    ghx : ndarray
        Response of every variable to the lagged state variables, of shape ``(n_variables, n_state_variables)``.
        Rows follow ``dr_order.var_order`` and columns follow the state variables in the same order.
    ghu : ndarray
        Response of every variable to the current shocks, of shape ``(n_variables, n_shocks)``, with rows in
        ``dr_order.var_order``.
    steady_state : ndarray
        Steady-state value of every variable, in model order.
    log_linearized : ndarray of bool
        Whether each variable, in model order, was log-linearized, so that its deviations are in logs.
    variable_names : list of str
        Variable names in model order.
    shock_names : list of str
        Shock names in model order.
    dr_order : DROrder
        Decision-rule ordering of the model.
    """

    ghx: np.ndarray
    ghu: np.ndarray
    steady_state: np.ndarray
    log_linearized: np.ndarray
    variable_names: list[str]
    shock_names: list[str]
    dr_order: DROrder

    @classmethod
    def from_policy_matrices(
        cls,
        T: np.ndarray,
        R: np.ndarray,
        steady_state: np.ndarray,
        log_linearized: np.ndarray,
        variable_names: list[str],
        shock_names: list[str],
        dr_order: DROrder,
    ) -> "FirstOrderPerturbationSolution":
        """
        Build the solution from full transition and selection matrices in model order.

        Parameters
        ----------
        T : ndarray
            Transition matrix, of shape ``(n_variables, n_variables)``.
        R : ndarray
            Selection matrix, of shape ``(n_variables, n_shocks)``.
        steady_state : ndarray
            Steady-state value of every variable, in model order.
        log_linearized : ndarray of bool
            Whether each variable, in model order, was log-linearized.
        variable_names : list of str
            Variable names in model order.
        shock_names : list of str
            Shock names in model order.
        dr_order : DROrder
            Decision-rule ordering of the model.

        Returns
        -------
        solution : FirstOrderPerturbationSolution
            The solution, keeping only the state columns of ``T``.
        """
        var_order = dr_order.var_order
        state_columns = var_order[dr_order.lag_positions]

        return cls(
            ghx=np.ascontiguousarray(T[np.ix_(var_order, state_columns)]),
            ghu=np.ascontiguousarray(R[var_order]),
            steady_state=steady_state,
            log_linearized=log_linearized,
            variable_names=variable_names,
            shock_names=shock_names,
            dr_order=dr_order,
        )

    @property
    def T(self) -> np.ndarray:
        """Transition matrix in model order, zero in the columns of variables that never appear at a lag."""
        var_order = self.dr_order.var_order
        state_columns = var_order[self.dr_order.lag_positions]

        n_variables = len(self.variable_names)
        T = np.zeros((n_variables, n_variables), dtype=self.ghx.dtype)
        T[np.ix_(var_order, state_columns)] = self.ghx
        return T

    @property
    def R(self) -> np.ndarray:
        """Selection matrix in model order."""
        R = np.empty_like(self.ghu)
        R[self.dr_order.var_order] = self.ghu
        return R

    def to_levels(self, deviations: np.ndarray) -> np.ndarray:
        """
        Convert deviations from the steady state into levels.

        A log-linearized variable's deviation is a log deviation, so its level is ``y_ss * exp(deviation)``. Every
        other variable's level is ``y_ss + deviation``.

        Parameters
        ----------
        deviations : ndarray
            Deviations from the steady state, with variables in model order on the last axis.

        Returns
        -------
        levels : ndarray
            Levels of the variables, with the shape of ``deviations``.
        """
        deviations = np.asarray(deviations, dtype=float)
        levels = self.steady_state + deviations
        logged = self.log_linearized
        levels[..., logged] = self.steady_state[logged] * np.exp(deviations[..., logged])
        return levels


@dataclass(frozen=True, eq=False)
class SecondOrderPerturbationSolution(FirstOrderPerturbationSolution):
    r"""
    Second-order perturbation solution of a DSGE model.

    The policy function is

    .. math::

        \hat{y}_t = g_x \hat{y}^s_{t-1} + g_u \varepsilon_t + \tfrac{1}{2} g_{xx} (\hat{y}^s_{t-1} \otimes
        \hat{y}^s_{t-1}) + g_{xu} (\hat{y}^s_{t-1} \otimes \varepsilon_t) + \tfrac{1}{2} g_{uu} (\varepsilon_t
        \otimes \varepsilon_t) + \tfrac{1}{2} g_{\sigma\sigma},

    with every row in ``dr_order.var_order`` and :math:`\hat{y}^s` the state variables in the same order. The
    first-order attributes are those of :class:`FirstOrderPerturbationSolution`.

    Attributes
    ----------
    ghxx : ndarray
        Second derivative with respect to the states, of shape ``(n_variables, n_state_variables, n_state_variables)``.
    ghxu : ndarray
        Cross derivative with respect to the states and the shocks, of shape
        ``(n_variables, n_state_variables, n_shocks)``.
    ghuu : ndarray
        Second derivative with respect to the shocks, of shape ``(n_variables, n_shocks, n_shocks)``.
    ghs2_operator : ndarray
        Matrix of shape ``(n_variables, n_shocks ** 2)`` mapping the vectorized shock covariance to
        :math:`g_{\sigma\sigma}`.
    """

    ghxx: np.ndarray
    ghxu: np.ndarray
    ghuu: np.ndarray
    ghs2_operator: np.ndarray

    @classmethod
    def from_first_order(
        cls,
        first_order: FirstOrderPerturbationSolution,
        ghxx: np.ndarray,
        ghxu: np.ndarray,
        ghuu: np.ndarray,
        ghs2_operator: np.ndarray,
    ) -> "SecondOrderPerturbationSolution":
        """Extend a first-order solution with the second-order coefficients solved around it."""
        first_order_fields = {field.name: getattr(first_order, field.name) for field in fields(first_order)}
        return cls(**first_order_fields, ghxx=ghxx, ghxu=ghxu, ghuu=ghuu, ghs2_operator=ghs2_operator)

    def ghs2(self, shock_cov: np.ndarray) -> np.ndarray:
        r"""
        Compute the risk correction :math:`g_{\sigma\sigma}` for a shock covariance.

        Parameters
        ----------
        shock_cov : ndarray
            Covariance of the shocks, of shape ``(n_shocks, n_shocks)``.

        Returns
        -------
        ghs2 : ndarray
            Risk correction of every variable, of shape ``(n_variables,)``, in ``dr_order.var_order``.
        """
        return self.ghs2_operator @ np.asarray(shock_cov, dtype=float).ravel()


@dataclass(frozen=True, eq=False)
class ThirdOrderPerturbationSolution(SecondOrderPerturbationSolution):
    r"""
    Third-order perturbation solution of a DSGE model.

    The policy function is that of :class:`SecondOrderPerturbationSolution` plus

    .. math::

        \tfrac{1}{6} g_{xxx} (\hat{y}^s \otimes \hat{y}^s \otimes \hat{y}^s)
        + \tfrac{1}{2} g_{xxu} (\hat{y}^s \otimes \hat{y}^s \otimes \varepsilon_t)
        + \tfrac{1}{2} g_{xuu} (\hat{y}^s \otimes \varepsilon_t \otimes \varepsilon_t)
        + \tfrac{1}{6} g_{uuu} (\varepsilon_t \otimes \varepsilon_t \otimes \varepsilon_t)
        + \tfrac{1}{2} g_{x\sigma\sigma} \hat{y}^s + \tfrac{1}{2} g_{u\sigma\sigma} \varepsilon_t,

    with :math:`\hat{y}^s = \hat{y}^s_{t-1}` and every row in ``dr_order.var_order``. The shocks are assumed to have
    zero third moments, so the policy has no :math:`g_{\sigma\sigma\sigma}` term and skewness in the shocks does not
    enter the solution.

    Attributes
    ----------
    ghxxx : ndarray
        Third derivative with respect to the states, of shape
        ``(n_variables, n_state_variables, n_state_variables, n_state_variables)``.
    ghxxu : ndarray
        Of shape ``(n_variables, n_state_variables, n_state_variables, n_shocks)``.
    ghxuu : ndarray
        Of shape ``(n_variables, n_state_variables, n_shocks, n_shocks)``.
    ghuuu : ndarray
        Of shape ``(n_variables, n_shocks, n_shocks, n_shocks)``.
    ghxss_operator : ndarray
        Tensor of shape ``(n_variables, n_state_variables, n_shocks ** 2)`` mapping the vectorized shock covariance to
        :math:`g_{x\sigma\sigma}`.
    ghuss_operator : ndarray
        Tensor of shape ``(n_variables, n_shocks, n_shocks ** 2)`` mapping the vectorized shock covariance to
        :math:`g_{u\sigma\sigma}`.
    """

    ghxxx: np.ndarray
    ghxxu: np.ndarray
    ghxuu: np.ndarray
    ghuuu: np.ndarray
    ghxss_operator: np.ndarray
    ghuss_operator: np.ndarray

    @classmethod
    def from_second_order(
        cls,
        second_order: SecondOrderPerturbationSolution,
        ghxxx: np.ndarray,
        ghxxu: np.ndarray,
        ghxuu: np.ndarray,
        ghuuu: np.ndarray,
        ghxss_operator: np.ndarray,
        ghuss_operator: np.ndarray,
    ) -> "ThirdOrderPerturbationSolution":
        """Extend a second-order solution with the third-order coefficients solved around it."""
        second_order_fields = {field.name: getattr(second_order, field.name) for field in fields(second_order)}
        return cls(
            **second_order_fields,
            ghxxx=ghxxx,
            ghxxu=ghxxu,
            ghxuu=ghxuu,
            ghuuu=ghuuu,
            ghxss_operator=ghxss_operator,
            ghuss_operator=ghuss_operator,
        )

    def ghxss(self, shock_cov: np.ndarray) -> np.ndarray:
        r"""
        Compute the state response to risk :math:`g_{x\sigma\sigma}` for a shock covariance.

        Parameters
        ----------
        shock_cov : ndarray
            Covariance of the shocks, of shape ``(n_shocks, n_shocks)``.

        Returns
        -------
        ghxss : ndarray
            Of shape ``(n_variables, n_state_variables)``, rows in ``dr_order.var_order``.
        """
        return self.ghxss_operator @ np.asarray(shock_cov, dtype=float).ravel()

    def ghuss(self, shock_cov: np.ndarray) -> np.ndarray:
        r"""
        Compute the shock response to risk :math:`g_{u\sigma\sigma}` for a shock covariance.

        Parameters
        ----------
        shock_cov : ndarray
            Covariance of the shocks, of shape ``(n_shocks, n_shocks)``.

        Returns
        -------
        ghuss : ndarray
            Of shape ``(n_variables, n_shocks)``, rows in ``dr_order.var_order``.
        """
        return self.ghuss_operator @ np.asarray(shock_cov, dtype=float).ravel()


@dataclass(frozen=True, eq=False)
class SymbolicPerturbationSolution:
    """
    Perturbation solution of a DSGE model as PyTensor graphs of its free parameters.

    The coefficients follow :class:`FirstOrderPerturbationSolution` and :class:`SecondOrderPerturbationSolution`,
    with rows in decision-rule order, but each is a graph that ``parameters`` feed.

    Attributes
    ----------
    ghx : TensorVariable
        Response of every variable to the lagged state variables, of shape ``(n_variables, n_state_variables)``.
    ghu : TensorVariable
        Response of every variable to the current shocks, of shape ``(n_variables, n_shocks)``.
    ghxx : TensorVariable or None
        Second derivative with respect to the states. None for a first-order solution.
    ghxu : TensorVariable or None
        Cross derivative with respect to the states and the shocks. None for a first-order solution.
    ghuu : TensorVariable or None
        Second derivative with respect to the shocks. None for a first-order solution.
    ghs2_operator : TensorVariable or None
        Matrix mapping the vectorized shock covariance to the risk correction. None for a first-order solution.
    steady_state : TensorVariable
        Steady-state value of every variable, in model order.
    parameters : dict of str to TensorVariable
        The free parameter inputs of the graphs, keyed by name.
    log_linearized : ndarray of bool
        Whether each variable, in model order, was log-linearized.
    variable_names : list of str
        Variable names in model order.
    shock_names : list of str
        Shock names in model order.
    dr_order : DROrder
        Decision-rule ordering of the model.
    """

    ghx: TensorVariable
    ghu: TensorVariable
    ghxx: TensorVariable | None
    ghxu: TensorVariable | None
    ghuu: TensorVariable | None
    ghs2_operator: TensorVariable | None
    steady_state: TensorVariable
    parameters: dict[str, TensorVariable]
    log_linearized: np.ndarray
    variable_names: list[str]
    shock_names: list[str]
    dr_order: DROrder
