Model and numerics
==================

This page summarizes what the tool computes, as far as it is needed to choose the inputs and to interpret the results. The modelling choices are discussed in detail in Chapter 4 of the thesis.

Governing equations
-------------------

The tool solves the quasi-1D Euler equations for the conservative variables per unit volume, with the area variation and the wall friction as source terms:

.. math::

   &\frac{\partial \mathbf{U}}{\partial t} + \frac{\partial \mathbf{F}}{\partial x} = \mathbf{S}, \qquad
   \mathbf{U} = \begin{bmatrix} \rho \\ \rho u \\ \rho e_0 \end{bmatrix}, \qquad
   \mathbf{F} = \begin{bmatrix} \rho u \\ \rho u^2 + p \\ \rho u h_0 \end{bmatrix}, \\[6pt]
   &\mathbf{S} = -\frac{1}{A}\frac{\mathrm{d}A}{\mathrm{d}x}\begin{bmatrix} \rho u \\ \rho u^2 \\ \rho u h_0 \end{bmatrix}
   - \begin{bmatrix} 0 \\ \tau_w P_w / A \\ 0 \end{bmatrix}

The flux is therefore that of the 1D Euler equations, and the Riemann solvers developed for them apply without modification. The walls are adiabatic. In the two-phase region, the equations are closed by the homogeneous equilibrium model (HEM): both phases have the same velocity, pressure, temperature and chemical potential, so that the mixture behaves as a single fluid with a particular equation of state. Vapour appears exactly at the saturation line, and metastable states are not represented.

Fluid properties
----------------

The conservative variables give the density :math:`\rho` and, after subtraction of the kinetic energy, the specific internal energy :math:`e` in every node. All other properties follow from an isochoric-isoenergetic flash in :math:`(\rho, e)`, performed by the routines of the property library: those of REFPROP, which CoolProp calls when ``FLUID_LIBRARY = REFPROP``, or those of CoolProp itself for its HEOS backend. The solver never calls a library directly; all requests pass through the FluidProperties interface, so that another library can be used without changes to the solver. The two-phase cases of the thesis use HEOS, which ran about four times faster than REFPROP in the author's runs, with nearly identical results. For a two-phase state, the flash returns the saturated liquid and vapour at the local temperature and the vapour quality :math:`y_V`; the void fraction then follows as :math:`\alpha_V = y_V \rho / \rho_V`. The integration tests compare this flash with an independent solution of the equilibrium conditions formulated by Giljarhus et al. [Giljarhus2012]_.

In the two-phase region, the speed of sound is a property of the model rather than of the fluid. By default (``TWO_PHASE_SOUND_SPEED_MODEL = hem``), the tool uses the equilibrium speed of sound of Saurel et al. [Saurel2008]_,

.. math::

   \frac{1}{\rho c^2} =
   \frac{\alpha_L}{\rho_L c_L^2} + \frac{\alpha_V}{\rho_V c_V^2}
   + T\left[\frac{\alpha_L \rho_L}{c_{p,L}}\left(\frac{\mathrm{d}s_L}{\mathrm{d}p}\right)_{\mathrm{sat}}^{2}
   + \frac{\alpha_V \rho_V}{c_{p,V}}\left(\frac{\mathrm{d}s_V}{\mathrm{d}p}\right)_{\mathrm{sat}}^{2}\right],

with the derivatives along the saturation curves evaluated by central differences with a pressure step of 1 kPa. This speed of sound drops discontinuously when the state crosses a saturation line, most strongly at the saturated-liquid line, which is the most frequent source of numerical difficulties. For the cases that start from a subcooled liquid or a dense supercritical state, this jump made the Roe-Arabi scheme diverge, also with the averaging of Clerc [Clerc2000]_ (Sec. 3.3), which takes the smaller of the two speeds of sound at an interface between a single-phase and a two-phase node. With ``TWO_PHASE_SOUND_SPEED_MODEL = wood``, the frozen speed of sound of Wood [Wood1941]_ (p. 361) is used instead, in which the phases exchange neither heat nor mass [Romei2021]_ (Eq. 4.24):

.. math::

   \frac{1}{\rho c^2} = \frac{\alpha_L}{\rho_L c_L^2} + \frac{\alpha_V}{\rho_V c_V^2}.

These are the first two terms of the HEM expression. The bracket of the HEM expression, which stems from the heat and mass exchange that keeps the phases in equilibrium, remains finite as :math:`\alpha_V \to 0` and causes the jump, whereas the speed of sound of Wood tends to that of the liquid at the saturated-liquid line. It allowed these cases to be evaluated. Single-phase states always use the equation of state. The selected speed of sound enters the time step, the Roe-type fluxes and the Mach number that selects the outlet treatment, but not the equation of state, so that the converged solution still satisfies the HEM; only the numerical dissipation and the boundary treatment change (:ref:`boundary-conditions`).

During the transient of a strong expansion, a node can briefly reach a pair :math:`(\rho, e)` below the triple line, for which the equation of state has no state, and the simulation stops. With ``TRIPLE_POINT_CLAMP_BOOL = True``, such a node gets the triple-point pressure instead, while its density and internal energy are kept, so that its state is inconsistent. The tool warns when the clamp first acts. The option is intended for expansions that reach the triple point only briefly; since a diverging solution is clamped as well, it can also hide a divergence.

The viscosity of the mixture, needed for the wall friction, follows from the correlation of Beattie and Whalley, :math:`\mu = \alpha_V \mu_V + (1 - \alpha_V)(1 + 2.5\,\alpha_V)\,\mu_L`.

Inside the saturation dome, pressure and temperature are not independent, and a flash in :math:`(p, T)` returns the saturated liquid rather than the mixture. A two-phase inlet must therefore be specified with a vapour quality instead of a temperature.

Discretization
--------------

The domain is divided into control volumes around the mesh nodes, bounded by interfaces halfway between neighbouring nodes (:numref:`fig-discretization`). One halo node is added beyond each end of the domain, at a distance equal to the adjacent node spacing; the boundary conditions are imposed in these nodes, and the area is kept constant there. Optionally, a refinement zone with a fixed number of uniformly spaced nodes is placed, for instance, around the throat. Outside this zone, the spacing grows linearly towards that of the uniform mesh.

.. _fig-discretization:

.. figure:: _static/figures/discretization.png
   :width: 90%
   :alt: Quasi-1D finite-volume discretization

   Quasi-1D finite-volume discretization of a planar nozzle, with the mesh refined around the throat and the halo nodes at both ends. Bottom: the control volume of node :math:`i`.

The planar topology has a rectangular cross-section of half-height :math:`y` and width :math:`W` (``NOZZLE_WIDTH``, 1 m by default), so that :math:`A = 2yW` and :math:`P_w = 2(2y + W)`, which includes the side walls; the axisymmetric topology gives :math:`A = \pi y^2` and :math:`P_w = 2\pi y`. The conservative variables are advanced with the explicit Euler method,

.. math::

   \mathbf{U}_i^{n+1} = \mathbf{U}_i^{n} + \frac{\Delta t_i}{\Delta x_i}\left(\mathbf{F}_{i-1/2}^{n} - \mathbf{F}_{i+1/2}^{n}\right) + \Delta t_i\, \mathbf{S}_i^{n},

where the time step follows from the CFL condition, :math:`\Delta t_i = \mathrm{CFL}\,\Delta x_i / (|u_i| + c_i)`. With global time stepping, all nodes advance with the smallest :math:`\Delta t_i`; with local time stepping, every node advances with its own.

.. _numerical-fluxes:

Numerical fluxes
----------------

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Scheme
     - Principle
     - Fluid models
   * - ``godunov``
     - exact Riemann solver
     - ideal gas
   * - ``roe``
     - Roe's approximate Riemann solver
     - ideal gas
   * - ``roe_arabi``
     - Roe averages with an averaged speed of sound, after Arabi et al. [Arabi2017]_; requires no derivatives of the equation of state
     - real fluid, including the HEM
   * - ``roe_vinokur``
     - averaged pressure derivatives that satisfy the Roe property, after Vinokur and Montagné [Vinokur1990]_
     - ideal gas and real fluid, including the HEM

The Roe-Arabi scheme was used for the two-phase cases of the thesis, since the derivatives of the equilibrium equation of state are discontinuous at the saturation line. Roe-type schemes admit non-physical expansion shocks where an eigenvalue changes sign, for instance at a sonic throat. They therefore optionally apply the entropy fix of Harten [Harten1983]_, which replaces small eigenvalue magnitudes by a smooth function,

.. math::

   |\tilde{\lambda}_k| \rightarrow \frac{1}{2}\left(\frac{\tilde{\lambda}_k^2}{\delta} + \delta\right) \quad \text{if } |\tilde{\lambda}_k| < \delta, \qquad \delta = \kappa\,\tilde{c},

with :math:`\kappa` = ``ENTROPY_FIX_COEFFICIENT``. The value 0.2 of the thesis cases follows a suggestion within the research group, not the literature; Pelanti et al. [Pelanti2001]_ review this and other entropy fixes. It is applied to all three eigenvalues; a variant limited to the acoustic waves is described in :doc:`appendix_automatic_termination`.

At low Mach number, as in the liquid upstream of the throat of a flashing nozzle, the artificial viscosity of the Roe scheme grows like :math:`1/M`, which leads to a loss of accuracy [Rieper2011]_. In the thesis cases that start from a subcooled liquid, run without entropy fix, this showed as a pressure error in the liquid that grew where the Mach number was low. With ``LOW_MACH_FIX_BOOL = True``, the ``roe_arabi`` flux applies the fix of Rieper [Rieper2011]_ (Eq. 3.15): in the strengths of the acoustic waves, the velocity jump is multiplied by the local Mach number, :math:`\Delta u \rightarrow \min(|\tilde{u}|/\tilde{c}, 1)\,\Delta u`, so that their dissipation in the momentum equation scales with the flow velocity instead of the speed of sound. Rieper reports stable explicit computations with the fix under the standard CFL condition, but with the forward Euler method of this tool it was only found stable up to a CFL number of about 0.5 at low Mach number. The fix restores the accuracy, not the efficiency: in the liquid, the time step is still set by its large speed of sound.

Second-order accuracy in space is obtained with MUSCL reconstruction of the primitive variables, which is not yet robust for all two-phase cases.

.. _initialization:

Initialization
--------------

``INITIALIZATION`` selects the initial state of a nozzle. With ``linear``, the nozzle is initialized after Cioffi et al. [Cioffi2025]_: the static pressure varies linearly between the inlet and the outlet, and every node receives the state on the inlet isentrope at its pressure. For a transparent outlet, one fifth of the inlet pressure is used as outlet pressure. If the inlet isentrope gives no valid state at that pressure, the tool finds the lowest valid outlet pressure by bisection and reports this with a warning. This initial state does not carry the same mass flow through every cross-section. In a nozzle with a large contraction, the converging part therefore starts with a large surplus of mass, which is stopped at the throat once the time marching starts: a water hammer. For case NA-9b of Nakagawa et al., a planar nozzle with an area ratio of about 42 between the inlet and the throat, the linear initialization accelerates the dense fluid to up to 78 m/s upstream of the throat, at up to 17 times the choked mass flow, and the pressure ahead of the throat rises to 24 MPa within 50 iterations, and peaks at 26 MPa, nearly three times the inlet total pressure, around iteration 100.

With ``isentropic_choked``, every node receives the steady isentropic state that carries the choked mass flow. On the isentrope of the inlet total state :math:`(s_0, h_0)`, the mass flux is

.. math::

   G(p) = \rho(p, s_0)\,\sqrt{2\,\bigl(h_0 - h(p, s_0)\bigr)}.

It vanishes at the total pressure and at low pressure, and :math:`\mathrm{d}G/\mathrm{d}p = 0` gives :math:`u^2 = (\partial p/\partial \rho)_s` at its maximum :math:`G^*`: the flow reaches the sound speed of the equation of state, i.e. the equilibrium sound speed for the HEM. The choked mass flow is :math:`\dot{m} = G^* A_\mathrm{throat}`, and every node receives the pressure at which :math:`G(p) = \dot{m}/A`, on the subsonic branch upstream of the throat and on the supersonic branch downstream. With an outlet, the subsonic branch is used downstream as well, so that the outlet starts subsonic and imposes its pressure, which a supersonic outlet would ignore. If the pressure of an outlet lies above the throat pressure and allows a smaller mass flow, the flow is not choked. For an inlet given by the total pressure and the vapour quality, the isentrope through that state is used. The mass flow is only exact without friction, but the initial state is free of the mass surplus of the linear initialization: for case NA-9b, the pressure never exceeds the inlet total pressure by more than 1.5 %. This initialization requires the real fluid model.

With ``uniform``, the domain is initialized with the uniform state of the configuration file; this is required for boundary conditions other than an inlet with an outlet or a transparent boundary. A shock tube is initialized with a left and a right state, separated by the interface given in the geometry file.

.. _boundary-conditions:

Boundary conditions
-------------------

The boundary conditions are imposed in the halo nodes, following [Toro2009]_. Their number and nature follow from the characteristics of the Euler equations: a subsonic inlet requires two physical conditions, a subsonic outlet one, and a supersonic outlet none.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Boundary condition
     - Imposed
     - Taken from the interior
   * - inlet, total :math:`(p_0, T_0)`
     - total enthalpy and entropy
     - velocity
   * - inlet, total :math:`(p_0, y_V)`
     - total pressure and static quality
     - velocity
   * - outlet, subsonic
     - back pressure
     - density and velocity
   * - outlet, supersonic
     - none
     - all (transparent)
   * - transparent
     - none
     - all, zero gradient
   * - reflective
     - zero mass flux
     - density, pressure and energy; velocity mirrored
   * - periodic
     - none
     - state of the opposite boundary

An outlet switches automatically to a transparent boundary once the Mach number of the adjacent interior node exceeds one. This Mach number uses the selected two-phase speed of sound. With ``hem``, the switch is consistent with the model. The speed of sound of Wood is larger, so that an outlet that is supersonic with the HEM speed of sound can still be treated as subsonic, as in the work of Romei [Romei2021]_ (Sec. 4.6.4). With :math:`u_e` the exit velocity, this is the case when

.. math::

   c_{\mathrm{HEM},e} < u_e < c_{\mathrm{Wood},e},

which can be checked by post-processing the exit state. The back pressure is then over-specified, and the solution should be shown to be independent of it, for instance by verifying that a lower back pressure leaves the mass flow unchanged.

Static inlet conditions are not supported. The static inlet state depends on the mass flow, and thus on the solution itself, and a fixed static pressure reflects the acoustic waves that reach the inlet during the transient, which can slow down the convergence.

Wall friction
-------------

The wall shear stress follows from the Darcy friction factor :math:`f`, evaluated with the correlation of Haaland [Haaland1983]_,

.. math::

   \tau_w = \frac{f}{8}\,\rho u^2, \qquad
   \frac{1}{\sqrt{f}} = -1.81\,\log_{10}\left[\frac{6.9}{\mathrm{Re}} + \left(\frac{\varepsilon/D}{3.7}\right)^{1.11}\right], \qquad
   \mathrm{Re} = \frac{\rho |u| D}{\mu},

with the hydraulic diameter :math:`D = 4A/P_w`, i.e. :math:`2y` for a circular and :math:`2Wh/(W + h)` with :math:`h = 2y` for a rectangular cross-section, and :math:`\varepsilon` the wall roughness. In the two-phase region, :math:`\mu` is the Beattie-Whalley viscosity [Beattie1982]_, so that the friction relies on a single-phase correlation with a mixture viscosity. Both were derived for flows in channels of constant cross-section, and have not been validated for short, strongly accelerating two-phase nozzle flows. Wall friction is optional, so that the frictionless solution, against which other authors report their results, remains available.

Convergence
-----------

A steady state is reached by time marching: the transient consists of pressure waves that cross the nozzle and are damped, so that its natural time scale is the acoustic transit time :math:`t_{\mathrm{ac}} = \int_0^L \mathrm{d}x / c`. Every iteration, the tool computes the change per transit

.. math::

   D = n_{\mathrm{ac}} \max_{q \in \{\rho, u, p, e\}} \max_i \frac{|q_i^{n+1} - q_i^{n}|}{\max_i |q_i^{n}|} , \qquad n_{\mathrm{ac}} = \sum_i \frac{\Delta x_i}{c_i \, \Delta t} ,

with :math:`n_{\mathrm{ac}}` the number of iterations per transit: the change the solution would still make during one transit at its current rate. Unlike the change per iteration, which is proportional to the time step, :math:`D` does not depend on the mesh. ``residuals.csv`` stores :math:`D` and the transits run for every iteration. With ``CONVERGENCE_CHECK_BOOL = True``, a nozzle simulation stops once :math:`D < \epsilon_{\mathrm{tol}}` has held for :math:`N_p` transits (``CONVERGENCE_TOLERANCE`` and ``CONVERGENCE_PATIENCE``). The maximum norm does not let a large local change be averaged out over the domain, and watching whole transits means that a wave still crossing the nozzle is seen. The thesis uses :math:`\epsilon_{\mathrm{tol}} = 10^{-5}` and :math:`N_p = 1`.

A stop leaves an iteration error: if the change shrinks by a factor :math:`\lambda` per transit, the change still to come is :math:`D \lambda / (1 - \lambda)`, a few times :math:`D` for the decay observed in the thesis cases. The residuals and the mass flow at the inlet, the throat and the outlet, which coincide at steady state, remain worth inspecting (:doc:`post_processing`).

Limitations
-----------

- Equilibrium only: metastable liquid, delayed flashing and finite-rate phase change are not resolved, so the critical mass flux of short nozzles with subcooled or low-quality inlets is under-predicted.
- Quasi-1D: boundary layers, oblique shocks and lateral phase separation are absent. The friction of a rectangular cross-section is that of a circular duct of the same hydraulic diameter, which ignores the corners.
- Closures: the walls are adiabatic, and the two-phase friction relies on a single-phase correlation with a mixture viscosity.
- Initialization and outlet: the mass surplus of the linear initialization causes a water hammer in nozzles with a large contraction; the isentropic choked initialization avoids this. With a transparent outlet, the flow regime reached can depend on the initial field: a run started from too high a pressure can converge to a subsonic solution. Once the exit is supersonic, the outlet becomes transparent, so that a back pressure high enough to drive a shock into the nozzle is ignored if the exit becomes supersonic during the transient; the converged solution can then depend on the initialization.
- Numerics: the discontinuous HEM speed of sound made the Roe-Arabi scheme diverge for liquid to vapour transitions, also with the averaging of Clerc. The speed of sound of Wood avoids this, but changes the numerical dissipation and the outlet treatment. The low-Mach fix limits the CFL number to about 0.5, and MUSCL reconstruction is not yet robust for all two-phase cases. The optional convergence check becomes less strict on finer meshes.
- The explicit scheme is limited by the CFL condition, and the iterative :math:`(\rho, e)` flash dominates the run time of a two-phase simulation.

References
----------

.. [Giljarhus2012] K\. E. T. Giljarhus, S. T. Munkejord and G. Skaugen, "Solution of the Span-Wagner equation of state using a density-energy state function for fluid-dynamic simulation of carbon dioxide", *Industrial & Engineering Chemistry Research* 51(2), 1006-1014, 2012.
.. [Saurel2008] R\. Saurel, F. Petitpas and R. Abgrall, "Modelling phase transition in metastable liquids: application to cavitating and flashing flows", *Journal of Fluid Mechanics* 607, 313-350, 2008.
.. [Arabi2017] S\. Arabi, J.-Y. Trépanier and R. Camarero, "A simple extension of Roe's scheme for real gases", *Journal of Computational Physics* 329, 16-28, 2017.
.. [Vinokur1990] M\. Vinokur and J.-L. Montagné, "Generalized flux-vector splitting and Roe average for an equilibrium real gas", *Journal of Computational Physics* 89(2), 276-300, 1990.

.. [Cioffi2025] A\. Cioffi, A. Bergamin, R. Agromayor and F. Haglind, "A hyperbolic one-dimensional model for two-phase flows in converging-diverging nozzles", *Journal of Turbomachinery* 148(3), 031017, 2025.
.. [Harten1983] A\. Harten, "High resolution schemes for hyperbolic conservation laws", *Journal of Computational Physics* 49(3), 357-393, 1983.
.. [Haaland1983] S\. E. Haaland, "Simple and explicit formulas for the friction factor in turbulent pipe flow", *Journal of Fluids Engineering* 105(1), 89-90, 1983.
.. [Beattie1982] D\. R. H. Beattie and P. B. Whalley, "A simple two-phase frictional pressure drop calculation method", *International Journal of Multiphase Flow* 8(1), 83-87, 1982.
.. [Toro2009] E\. F. Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed., Springer, 2009.

.. [Clerc2000] S\. Clerc, "Numerical simulation of the homogeneous equilibrium model for two-phase flows", *Journal of Computational Physics* 161(1), 354-375, 2000.
.. [Wood1941] A\. B. Wood, *A Textbook of Sound*, The Macmillan Company, New York, 1941.
.. [Romei2021] A\. Romei, *Turbomachinery operating in the non-ideal compressible fluid-dynamic regime: a step towards next-generation power systems*, PhD thesis, Politecnico di Milano, 2021. https://www.politesi.polimi.it/handle/10589/175160
.. [Rieper2011] F\. Rieper, "A low-Mach number fix for Roe's approximate Riemann solver", *Journal of Computational Physics* 230(13), 5263-5287, 2011.
