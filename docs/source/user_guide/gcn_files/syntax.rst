GCN Syntax
==========

A GCN file describes a DSGE model as a set of blocks. Each block is one agent's optimization problem, or a group of
equations that belong together, such as an exogenous process. gEconpy derives the first-order conditions of every
optimization block, collects them with the identities, and builds the model's system of equations from the result.
The format follows the R package gEcon, and files written for gEcon parse without changes.

Every sample on this page is read from the RBC model shipped with the package, ``gEconpy/data/GCN Files/RBC.gcn``,
which you can load with :func:`~gEconpy.data.examples.get_example_gcn`. The full file is at the end of the page.


Variables, parameters and time
------------------------------

Whitespace is not meaningful. Statements end with a semicolon, so a long equation can span several lines. Comments
start with ``#``.

A variable is a name followed by square brackets giving its time index: ``C[]`` is consumption at time :math:`t`,
``K[-1]`` is capital chosen in the previous period, and ``U[1]`` is next period's utility. Following Dynare, a
predetermined stock such as capital enters with a lag. ``E[][U[1]]`` is the expectation of ``U[1]`` conditional on
information at :math:`t`. ``K[ss]`` refers to the steady-state value of ``K``.

A parameter is a name with no square brackets, such as ``beta`` or ``alpha``. There are no reserved parameter
names, so ``beta`` is fine where Dynare would need ``betta``.


The household block
-------------------

The household block of the RBC model uses every component an optimization block can have:

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
   :start-at: block Household
   :end-before: block Firm

The block states the problem

.. math::

    \begin{aligned}
        & \max_{C_t, L_t, I_t, K_t} U_t = \sum_{t=0}^\infty \beta^t \left ( \frac{C_t^{1 - \sigma_C}}{1 - \sigma_C} - \frac{L_t^{1 + \sigma_L}}{1 + \sigma_L} \right ) \\
        \text{subject to} & \\
        & C_t + I_t = r_t K_{t-1} + w_t L_t \\
        & K_t = (1 - \delta) K_{t-1} + I_t
    \end{aligned}

A block can hold seven components.

``definitions``
    Helper equations that are substituted into the other equations of the same block and then discarded. They
    never enter the model's system of equations, and a name defined here is not visible in other blocks. The RBC
    household defines the period utility function once so the objective stays short:

    .. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
       :language: text
       :start-at: definitions
       :end-at: };
       :dedent:

``controls``
    The variables the agent chooses. gEconpy forms a Lagrangian and differentiates it with respect to each control.
    These are the variables under the :math:`\max` operator above:

    .. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
       :language: text
       :start-at: controls
       :end-at: };
       :dedent:

``objective``
    A single equation giving the function the agent maximizes over an infinite horizon. The infinite sum in the
    mathematical statement cannot be written directly, so the objective is written as a Bellman equation:

    .. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
       :language: text
       :start-at: objective
       :end-at: };
       :dedent:

``constraints``
    The equations the optimization must respect. Every constraint gets a Lagrange multiplier. Writing ``: name[]``
    after a constraint names its multiplier, and a multiplier you name can be used elsewhere in the block, for
    example in an identity such as ``Q[] = q[] / lambda[]`` for Tobin's Q. A constraint with no name still gets a
    multiplier with a generated name.

    .. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
       :language: text
       :start-at: constraints
       :end-at: };
       :dedent:

``identities``
    Equations that are part of the model but not of any optimization problem. Unlike definitions they are kept in
    the system of equations, and unlike constraints they get no multiplier. The firm block below uses one for the
    perfect-competition condition ``mc[] = 1``, and the technology block uses one for the shock process.

``shocks``
    The exogenous innovations, as ``varexo`` in Dynare. Each shock is a variable that gEconpy treats as a
    zero-mean disturbance:

    .. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
       :language: text
       :start-at: shocks
       :end-at: };
       :dedent:

    A shock can also declare its distribution with ``~``. The linearized RBC test model gives its technology shock a
    standard deviation ``sigma_A``:

    .. literalinclude:: ../../../../tests/_resources/test_gcns/rbc_linearized.gcn
       :language: text
       :start-at: shocks
       :end-at: };
       :dedent:

    ``sigma_A`` is an ordinary parameter. It gets its value and prior in a ``calibration`` block, here
    ``sigma_A ~ maxent(Gamma(), lower=0.001, upper=0.1) = 0.01;``, and it is estimated like any other parameter.
    Every name in a shock's distribution must be a parameter with a value. A shock declaration takes no
    ``= value``, because a shock is drawn from its distribution and has no value of its own.

    When every shock declares a distribution and no shock argument is passed,
    :func:`~gEconpy.model.statistics.covariance.stationary_covariance_matrix`,
    :func:`~gEconpy.model.simulate.simulate` and the other moment functions use the covariance the declarations
    imply. :meth:`~gEconpy.model.model.Model.shock_cov_matrix` returns that covariance, and the statespace model builds
    its shock covariance from the same declarations. Only ``Normal`` shocks have a covariance so far.

``calibration``
    Values, priors and calibrating equations for the block's parameters. See `Parameters`_ below.


The firm and the technology process
-----------------------------------

The firm minimizes total cost subject to a Cobb-Douglas production technology. The RBC model writes the minimization
by negating the objective, which is what gEcon requires:

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
   :start-at: block Firm
   :end-before: block Technology_Shocks

The ``@minimize`` tag is clearer. gEconpy negates the objective internally before forming the
Lagrangian, so the first-order conditions are those of the minimization program, and the variable keeps a positive
steady state that can be log-linearized. The firm block of a two-block test model writes the same problem with the
tag:

.. literalinclude:: ../../../../tests/_resources/test_gcns/rbc_2_block_minimize.gcn
   :language: text
   :start-at: block Firm

An explicit ``@maximize`` tag is accepted and is the default when no tag is present.

The technology process is not part of any agent's problem, so it gets a block of its own with an identity for the
law of motion, a shock, and the persistence parameter:

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
   :start-at: block Technology_Shocks

This is :math:`\log A_t = \rho_A \log A_{t-1} + \epsilon_{A,t}`.


Parameters
----------

Every parameter that appears in an equation needs a value in some ``calibration`` block, or the file fails to parse
with :class:`~gEconpy.exceptions.OrphanParameterError`. There are three ways to give one.

**A fixed value.** ``alpha = 0.35;`` sets the parameter and nothing else.

**A prior and a starting value.** The ``~`` operator attaches a prior distribution, and ``= value`` after it gives
the starting value gEconpy uses for every task that is not estimation, such as solving the steady state or the
perturbation. The starting value is required. A prior with no starting value leaves the parameter with no value,
and parsing fails. The RBC household calibration attaches a prior to each of its four parameters:

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
   :start-at: calibration
   :end-at: };
   :dedent:

Priors are `preliz <https://preliz.readthedocs.io/en/latest/>`_ distributions, written with preliz's names and
parameter names, for example ``Normal(mu=1.5, sigma=0.1)`` or ``Gamma(alpha=2, beta=1)``. Every distribution in
preliz's gallery is accepted. Four wrappers modify a distribution. ``maxent(dist, lower=, upper=, mass=)`` picks the
distribution's parameters so that ``mass`` of its probability lies between the bounds, which is how the RBC model
writes its priors. ``Truncated(dist, lower=, upper=)`` and ``Censored(dist, lower=, upper=)`` bound a
distribution's support. ``Hurdle(dist, psi=)`` mixes it with a point mass at zero.

**A calibrating equation.** Give a steady-state relationship the parameter must satisfy, followed
by ``->`` and the parameter name. gEconpy solves for the parameter together with the steady state:

.. code-block:: text

    calibration
    {
        L[ss] / K[ss] = 0.36 -> alpha;
    };

Here ``alpha`` takes whatever value makes the steady-state labor to capital ratio equal 0.36. A calibrated parameter
cannot also have a prior.


Excluding an equation
---------------------

A constraint is sometimes needed to solve an agent's problem but redundant in the final system. The household budget
constraint is the usual case: with an aggregate resource constraint ``Y[] = C[] + I[]`` elsewhere in the model, Walras'
law makes the two redundant. The ``@exclude`` tag above a constraint keeps it for the first-order conditions and drops
it from the system. Its multiplier is still created and remains a model variable.

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC_two_household.gcn
   :language: text
   :start-at: @exclude
   :end-at: q[];
   :dedent:


Naming an equation
------------------

A table or a figure needs a caption for each equation, and the generated one is often not what a paper calls it.
The ``@name`` tag gives an equation the caption it should print under:

.. code-block:: text

   constraints
   {
       @name = "Budget constraint"
       C[] + I[] = r[] * K[-1] + w[] * L[] : lambda[];
   };

A first-order condition has no source text of its own, since gEconpy derives it. Its caption therefore attaches to
the control it comes from, and the tag is spelled ``@foc_name`` to say which of the two it names:

.. code-block:: text

   controls
   {
       @foc_name = "Consumption Euler equation"
       C[];

       L[], K[];
   };

A tag applies to the entry it sits above, and an entry ends at its semicolon. ``L[], K[];`` above is one untagged
entry holding two controls. A ``@foc_name`` above a comma-separated list is an error, because several controls
produce several conditions and one caption cannot say which it means.

Neither tag is required, and an untagged equation prints without a caption. An untagged first-order condition
is instead printed under the derivative it came from, as :math:`\partial \mathcal{L} / \partial C_t = 0`, which
says which control it belongs to without a caption having to.


The steady state block
----------------------

A block named ``Steady_State`` (or ``SS``, ``SteadyState``, ``STEADY``) holds analytical steady-state relationships.
It can go anywhere in the file, because the file is not read top to bottom, and it may contain ``definitions`` and
``identities`` only. Any variable or parameter of the model can be used in it. The RBC model gives its complete
steady state:

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
   :start-at: block Steady_State
   :end-before: block Household

The equations are taken as given and are not checked. If a steady state cannot be found, they are the first thing to
verify. A partial steady state is fine: the equations given are used, and the remaining variables go to the numerical
solver.

Solving one variable numerically
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some steady states have a closed form for every variable but one, which is pinned by an equation that has no
analytical solution. An identity of the steady state block can name that variable and the equation with ``root``, and
give every other value as a formula in it:

.. code-block:: text

    block Steady_State
    {
        identities
        {
            w_I[ss] = root(gamma_I * Y_I[ss] / L_I[ss] - w_I[ss], method=newton, x0=0.7);

            L_I[ss] = (1 - omega) * L_HI[ss];
            Y_I[ss] = A_I[ss] * L_I[ss] ^ gamma_I;
            # every other formula, in terms of w_I[ss]
        };
    };

``root(expr, ...)`` solves ``expr = 0`` for the variable on the left-hand side, and ``minimize(expr, ...)`` returns the
value of that variable at which ``expr`` is smallest. The expression can read the other entries of the block, which
are substituted into it before it is solved. Every equation of the model is then checked against the result, as for
any other analytical steady state, and the steady state is available to
:func:`~gEconpy.model.build.statespace_from_gcn` as well as to :func:`~gEconpy.model.build.model_from_gcn`.

The method names are those of :func:`scipy.optimize.root_scalar` and :func:`scipy.optimize.minimize_scalar`. Each
method starts from one keyword:

=============  ============================================  ==========================
Call           Methods                                       Starting point
=============  ============================================  ==========================
``root``       ``brentq``, ``brenth``, ``bisect``,            ``bounds=[a, b]``
               ``ridder``, ``toms748``
``root``       ``newton``, ``secant``, ``halley``             ``x0=value``
``minimize``   ``bounded``                                    ``bounds=[a, b]``
``minimize``   ``brent``, ``golden``                          ``bracket=[a, b]``, optional
=============  ============================================  ==========================

The keywords take numbers, and an interval takes two numbers in increasing order. A call is the whole right-hand side
of an identity in the steady state block, its expression must depend on the variable it solves for, and one call may
read the variable of another only if the second does not read the first back.


.. _special-blocks:

Special blocks
--------------

Four blocks apply to the whole file and sit outside any agent's block.

``tryreduce`` lists variables that gEconpy should try to eliminate from the system by substitution, which makes the
model smaller before it is solved. The RBC model removes the two objective values, which nothing else depends on:

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
   :start-at: tryreduce
   :end-at: };

``symbols`` declares each variable and parameter once, giving it a readable name, a rendering for each output
language, a support, and a provenance for its calibrated value. Every field is optional:

.. code-block:: text

    symbols
    {
        K[]
        {
            name = "Capital stock";
            bounds = (0, None);
        };

        C[]
        {
            name = "Consumption";
            latex = "\mathcal{C}";
            typst = "cal(C)";
        };

        alpha
        {
            name = "Capital share of output";
            source = "Smets and Wouters (2007)";
            bounds = (0, 1);
        };
    };

``latex`` and ``typst`` override the rendering a printer would otherwise infer, each for one output language.
The two languages share no syntax, so declaring one says nothing about the other, and a printer with no override
for its own language falls back to the name it infers. A symbol declaring only ``latex`` therefore renders as
``\mathcal{C}_{t}`` in LaTeX and ``C_(t)`` in Typst.

``bounds`` is the canonical record of a symbol's support, written ``(lower, upper)`` with ``None`` for an unbounded
side. Bounds are open, so ``(0, None)`` means strictly positive. A declared bound both attaches the matching sympy
assumptions, which let gEconpy simplify a power or log-linearize without a sign check, and chooses the
reparametrization the steady-state solver uses for that symbol.

The sympy assumption keywords may be written directly as a shorthand for the bound they imply. ``positive = True`` is
the same declaration as ``bounds = (0, None)``, and ``unit_interval = True`` the same as ``bounds = (0, 1)``. The
keywords gEconpy accepts are ``positive``, ``negative``, ``nonpositive``, ``nonnegative``, ``nonzero``, ``real``,
``integer``, ``finite`` and ``unit_interval``. Of these only the sign keywords describe a support; ``real`` and
``finite`` hold for every symbol already, and ``integer`` and ``nonzero`` are facts sympy cannot derive from a bound.

A variable and a parameter may share a name, as a time-varying discount factor ``beta[]`` alongside the level
``beta`` it reverts to. They are different symbols and are declared separately. Declaring the same symbol twice, or
giving it a bound and a sign keyword that exclude each other, is an error.

``assumptions`` is the deprecated predecessor of ``symbols``. It groups names under each assumption rather than
giving each symbol one entry, and it cannot tell a variable from a parameter of the same name. It still parses, and
emits a warning naming the ``symbols`` block that replaces it.

``options`` holds file-level settings. ``linear = True;`` declares that the model is already linear, so gEconpy skips
linearization. The gEcon output options, such as ``output logfile = TRUE;``, are accepted so that gEcon files parse and
are otherwise ignored.


How first-order conditions are derived
--------------------------------------

For the household problem above, gEconpy forms the Lagrangian

.. math::

    \mathcal{L} = \sum_{t=0}^\infty \beta^t \left ( \frac{C_t^{1 - \sigma_C}}{1 - \sigma_C} - \frac{L_t^{1 + \sigma_L}}{1 + \sigma_L} \right ) - \lambda_t (C_t + I_t - r_t K_{t-1} - w_t L_t) - q_t (K_t - (1 - \delta) K_{t-1} - I_t)

and differentiates it with respect to each control:

.. math::

    \begin{aligned}
        & \frac{\partial \mathcal{L}}{\partial C_t} = 0 \Rightarrow C_t^{-\sigma_C} - \lambda_t = 0 \\
        & \frac{\partial \mathcal{L}}{\partial L_t} = 0 \Rightarrow -L_t^{\sigma_L} + \lambda_t w_t = 0 \\
        & \frac{\partial \mathcal{L}}{\partial I_t} = 0 \Rightarrow -\lambda_t + q_t = 0 \\
        & \frac{\partial \mathcal{L}}{\partial K_t} = 0 \Rightarrow -q_t + \beta \mathbb{E} \left [ \lambda_{t+1} r_{t+1} + q_{t+1} (1 - \delta) \right ] = 0
    \end{aligned}

Internally, gEconpy makes the substitutions from ``definitions`` first, then builds the Lagrangian as the objective's
right-hand side minus each multiplier times its constraint written as ``lhs - rhs``. It negates an objective tagged
``@minimize`` before that step. The derivative with respect to a control is taken through time using
:class:`~gEconpy.classes.time_aware_symbol.TimeAwareSymbol`: for a control :math:`x_t` the total derivative is
:math:`\partial \mathcal{L}_t / \partial x_t + \beta \, \partial \mathcal{L}_{t+1} / \partial x_t + \beta^2 \,
\partial \mathcal{L}_{t+2} / \partial x_t + \ldots`, and the sum stops at the first term that is identically zero.
The first-order conditions, the objectives, the constraints not tagged ``@exclude``, and the identities together form
the model's system of equations.


Rendering the model as LaTeX
----------------------------

:meth:`~gEconpy.model.model.Model.to_latex` renders the whole system as an ``align`` environment:

.. code-block:: python

    from gEconpy import model_from_gcn
    from gEconpy.data import get_example_gcn

    model = model_from_gcn(get_example_gcn("RBC"), verbose=False)
    print(model.to_latex())

An unannotated file already produces usable output. A symbol's name becomes a greek letter when it names one, so
``alpha`` renders as :math:`\alpha` and ``epsilon_A`` as :math:`\varepsilon_{A,t}`, which is the convention in the
macro literature. An underscore separates the stem from a subscript, and the time index joins it. A name longer
than one character that is not greek is wrapped in ``\text{}``, so ``mc`` renders as :math:`\text{mc}_t` instead of
reading as a product of :math:`m` and :math:`c`. The ``latex`` field of a :ref:`symbols entry <special-blocks>` replaces
the whole name for the cases this cannot infer, and only the time index is added to it. The time index joins a
subscript the override ends with, so ``p_H_tilde`` declared as ``\hat{p}_H`` renders as :math:`\hat{p}_{H,t}`.

An equation you wrote keeps the two sides you wrote. A first-order condition has no source text, so it prints as
its residual equal to zero. Labels from ``@name`` and ``@foc_name`` become ``\tag``, and an unlabeled first-order
condition is prefixed with its derivative instead, aligned so the ``\implies`` falls in the same column as every
other equation's ``=``.

The parser drops the expectation operator, because first-order perturbation is certainty equivalent, so no stored
equation carries one. Every lead came from under an expectation, so ``to_latex`` puts it back: a term containing a
lead variable renders under :math:`\mathbb{E}_t`. Pass ``expectations=False`` for a perfect-foresight model, where
leads are deterministic and the operator would be wrong.


Naming a block
--------------

A block name is an identifier, and its casing is yours. ``block Household`` and ``block Ricardian_Household``
both work, an underscore reads as a word break, and the name becomes a section heading in a generated table.

Write a name in all caps and gEconpy lowercases it before capitalizing the first word, because an all-caps name
carries no case information to preserve. ``HOUSEHOLD`` reads as "Household" and ``TECHNOLOGY_SHOCKS`` as
"Technology shocks", which keeps files written in the older convention rendering sensibly. The cost is that an
acronym cannot survive: ``VAR_SYSTEM`` reads as "Var system". Case the name yourself and it is left alone, so
``VAR_System`` reads as "VAR System".

Block names also form the first part of an equation's id, so ``block Household`` gives ids like
``Household.foc.C`` in error messages and tables.


Publication tables
------------------

:meth:`~gEconpy.model.model.Model.table` returns one group of the model as data. The groups are
``equations``, ``variables``, ``shocks``, ``parameters``, ``estimates``, ``steady_state`` and
``steady_state_estimates``:

.. code-block:: python

    from gEconpy import model_from_gcn
    from gEconpy.data import get_example_gcn

    model = model_from_gcn(get_example_gcn("RBC"), verbose=False)
    print(model.write_table("parameters", caption="Calibration", label="tab:calib", booktabs=True))
    model.table("equations").to_frame()

:meth:`~gEconpy.model.model.Model.write_table` renders a group as markup for a document. It takes ``caption``
and ``label``, which wrap the table so it can be cross-referenced, ``size`` for a font size, ``widths`` to
replace the column specifiers, and ``booktabs`` for rules above the header, below it and below the last row
rather than a full grid. ``landscape=True`` turns a table too wide for the text onto a page of its own, in a
``sidewaystable`` that needs ``\usepackage{rotating}`` and on a flipped page in Typst. Pass ``path`` to write
the markup to a file as well as returning it.

``writer`` chooses the language, either ``"latex"`` or ``"typst"``:

.. code-block:: python

    model.write_table("parameters", writer="typst", caption="Calibration", label="tab:calib", booktabs=True)

Three of the style options are values in the target language rather than gEconpy's own, because each language
spells them itself. ``size`` is a LaTeX size command without its backslash, as ``small``, and a Typst length,
as ``9pt``. ``widths`` is one LaTeX column specifier per column, as ``p{0.3\linewidth}``, and one Typst width,
as ``30%``. ``caption`` is passed through unescaped in both, so it can carry math.

A table's cells hold markup rather than model objects, so ``writer`` also chooses the language the rows are
built in. :meth:`~gEconpy.model.model.Model.table` takes the same choice as ``markup`` when you want the rows
themselves.

The equation table renders as an ``align`` environment and uses ``\intertext`` for its headings, and the
expectation operator renders as ``\mathbb{E}``, so the document needs ``amsmath`` and ``amssymb``. A
caption becomes a ``\tag``, which replaces the equation number, so a tagged equation cannot be
cross-referenced with ``\ref``.

Typst has no ``intertext``, so there the equation table is one aligned math block per model block, each under
a heading of its own. A caption is pushed to the right margin with ``h(1fr)``, which is what Typst gives in
place of a ``tag``.

Each table builds its rows once and renders them on demand, so ``to_latex``, ``to_typst`` and ``to_frame``
cannot disagree about what is in the table. The equation table carries a row per equation with its block, its id, its caption
and its two rendered sides, and groups the rows under a heading per block. The calibration table carries a row
per parameter with its symbol, the ``name`` and ``source`` it declares, its value and its prior.

A calibrated parameter is solved for rather than set, so its value is empty. A column that is empty for every
row is dropped from the rendered table, so a model that declares no ``source`` does not print a blank
citation column.
``to_frame`` keeps every column, because it is data rather than a printed table.

The ``estimates`` group is a table of the estimated parameters. Without sampler output it lists every
parameter the GCN file gives a prior, with the prior's family and statistics. Passing sampler output as the
``idata`` build option adds each parameter's posterior mean, standard deviation and interval:

.. code-block:: python

    model.write_table("estimates", build_options={"idata": idata}, caption="Estimates", booktabs=True)
    model.table("estimates", idata=idata, diagnostics=True).to_frame()

The table is built on the model from :func:`~gEconpy.model.build.model_from_gcn`, and ``idata`` can come
from sampling the statespace of the same file, because the table looks up each parameter in the posterior under
the name the statespace samples it as.

With sampler output, the rows come from the posterior. A row is every scalar posterior variable that names a
model parameter, a shock standard deviation or a measurement error ``error_sigma_<variable>``, because a prior
written only in the PyMC model is as much an estimate as one written in the GCN file. A shock standard deviation
is named as the GCN file names it, or ``sigma_<shock>`` when the file gives it no prior. ``var_names`` adds any
other posterior variable. A parameter with a GCN prior and no posterior draws was held fixed, so it is not a row.

When the sampler output has a ``prior`` group, its draws are the prior a row reports. The GCN file's
declaration prints only where the draws match it. A prior that the PyMC model replaced, or that was never
declared, prints the statistics of its draws and no family. The mode and the entropy need a density estimate,
so a prior known only from draws leaves them empty.

``prior_stats`` and ``include_prior_params`` choose the prior columns, as they do for the parameters table.
``ci_kind`` chooses an ``"hdi"`` or ``"eti"`` interval and ``ci_prob`` its mass. The defaults are an HDI at
arviz's ``stats.ci_prob``, and the column heading names both, as ``89% HDI``. ``diagnostics=True`` adds the
Monte Carlo standard errors of the mean and standard deviation, the bulk and tail effective sample sizes, and
:math:`\hat{R}`.

Three tables report the steady state:

.. code-block:: python

    model.write_table("variables", build_options={"steady_state": True}, booktabs=True)
    model.write_table("steady_state")
    model.write_table("steady_state_estimates", build_options={"idata": idata}, booktabs=True)

``steady_state=True`` on the ``variables`` group solves the steady state at the current calibration and adds a
column of values. It also takes the result of :meth:`~gEconpy.model.model.Model.steady_state`, so a steady
state solved with non-default options prints as it was solved.

The ``steady_state`` group prints the file's ``steady_state`` block as an ``align`` environment, in the form the
author wrote it. A name the solver eliminated, such as a marginal cost fixed at one, still prints there. A
model built without a parsed file, or from a file with no ``steady_state`` block, prints the relationships it
holds instead. Those have every other steady-state value inlined, so each is printed with any subexpression
that is another variable's solution replaced by that variable. ``K_ss`` prints as ``alpha * Y_ss / r_ss``
rather than with the expressions for ``Y_ss`` and ``r_ss`` written out.

The ``steady_state_estimates`` group summarizes the steady state that each parameter draw implies. It solves
the steady state at every draw and reports the prior moments next to the posterior mean, standard deviation
and interval. The prior draws come from the ``prior`` group of ``idata`` when it has one, and otherwise
``prior_draws`` draws, 1000 by default, are taken from the GCN file's priors with ``random_seed``. Without
``idata`` the table has the prior half alone. A draw whose steady state fails to solve is left out, and a
warning reports how many were. The mode and the entropy need a density estimate, so they stay empty here.


The notebook representation
---------------------------

A model is its own representation in a notebook, so looking at it is enough:

.. code-block:: python

    from gEconpy import model_from_gcn
    from gEconpy.data import get_example_gcn

    model = model_from_gcn(get_example_gcn("RBC"), verbose=False)
    model

The view has two halves from two sources. The variables, shocks and parameters come from the built model, with
each symbol's ``name`` as its description and its prior and value beside it. The blocks come from the parsed
file, so each one shows the program its author wrote: the objective under a ``max`` or ``min`` over the
controls, the constraints beneath it with any named multiplier, and the definitions and identities after. The
solved blocks hold post-simplification equations and would show something nobody wrote.

A model built without a parsed file has no authored blocks, so it shows the first half alone and its steady
state in the substituted form the solver holds.

Nothing typesets the mathematics here. Every frontend that displays HTML output already runs its own
typesetter over it, and a Sphinx page does so for any subtree whose class it lists in ``processHtmlClass``.
Every color is a CSS variable taken from the JupyterLab theme, so the view follows a dark theme instead of
rendering dark on dark.

:func:`~gEconpy.model.html.print_gcn_file` shows the same block view for a file that has not been built yet.
Nothing is solved, so it has no symbol tables and no first-order conditions.


The complete RBC file
---------------------

.. literalinclude:: ../../../../gEconpy/data/GCN Files/RBC.gcn
   :language: text
