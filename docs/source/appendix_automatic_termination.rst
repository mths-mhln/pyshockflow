Appendix: experimental branch
=============================

.. warning::

   The functionality described here is highly experimental and not final. It is not part of the main branch.

The branch ``automatic_termination`` contains an entropy fix that is only applied to the acoustic waves, and the mesh sequencing. Its convergence check per acoustic transit is now on the main branch (see :doc:`model`).

.. code-block:: bash

   git checkout automatic_termination

Automatic termination
---------------------

Earlier, the main branch stopped a nozzle simulation once the largest relative change of the flow variables between two iterations remained below a tolerance for a fixed number of iterations. The branch replaced this check by one that does not depend on the mesh, combined with mesh sequencing. The check has since moved to the main branch; the mesh sequencing has not.

Background
^^^^^^^^^^

Earlier versions combined the check of the main branch with mesh sequencing: after every stop, the mesh was refined, until the solutions on two successive meshes agreed to within a second tolerance. The author found that the check became less strict with every refinement, since the change per iteration is proportional to the time step, which halves when the number of nodes doubles. For the cases of Berana et al., the finest meshes were therefore stopped after less than one acoustic transit of the nozzle, long before the steady state was reached, so that the agreement between successive meshes was overestimated. The mesh sequencing was consequently removed from the main branch, and the check was kept with this limitation stated.

Approach on the branch
^^^^^^^^^^^^^^^^^^^^^^

On the ``automatic_termination`` branch, the change per iteration is multiplied by the number of iterations in which an acoustic wave crosses the nozzle. The check thus estimates how much the solution would still change during one transit at its current rate, which, unlike the change per iteration, does not depend on the mesh. ``CONVERGENCE_TOLERANCE`` applies to this change per transit (default ``1e-4``), and ``CONVERGENCE_PATIENCE`` counts transits instead of iterations (default ``1``). The mesh sequencing keys are described in the documentation of that branch.

Open points
^^^^^^^^^^^

- The defaults are not yet justified. How close the stopped solution lies to the steady state depends on how slowly the last disturbances decay: on the coarsest meshes of the cases of Berana et al., the residual fell by one order of magnitude only every eight transits or so.
- On fine meshes, a transit takes tens of thousands of iterations, so that the run time of a converged mesh sequence is not yet known.
- The check has only been tested on the regression cases.

Entropy fix on the acoustic waves only
--------------------------------------

On the main branch, the entropy fix (see :doc:`model`) is applied to all three eigenvalues, :math:`u - c`, :math:`u` and :math:`u + c`. In a liquid at low Mach number, :math:`|u| < \kappa c`, so that the contact wave is dissipated with at least :math:`\kappa c / 2` instead of :math:`|u|`. In the Roe-Arabi flux, this extra dissipation enters the mass and momentum equations, but not the energy equation. The author found that this acts as a numerical heat flux from the mixture into the liquid ahead of the flash front, which shifted the expansion path of the Moby Dick case MD-20d by up to 55 J/(kg K) in entropy (``analysis_MD20d/entropy_shift.md`` on the branch ``analysis-md20d``).

On the branch, the fix is therefore only applied to :math:`u - c` and :math:`u + c`, and the contact wave keeps :math:`|u|`. An expansion shock can only form in a transonic rarefaction, which the contact wave, being linearly degenerate, cannot be [LeVeque2002]_ (Sec. 13.8.4 and 15.3.5). Pelanti et al. [Pelanti2001]_ likewise recommend applying the fix only to the acoustic waves, since dissipation added to the contact discontinuity may reduce the accuracy. In practice, the fix is then only active close to a sonic point.

Open points
^^^^^^^^^^^

- On the cases of Nakagawa et al., Zhu and Elbel and Moby Dick, the results agree with those without entropy fix to within 0.07 % of the inlet pressure, so that its benefit has not been shown.
- The thruster regression case changes by 0.16 % in density, so that its reference solution was regenerated on the branch.

References
----------

.. [LeVeque2002] R\. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge University Press, 2002.
.. [Pelanti2001] M\. Pelanti, L. Quartapelle and L. Vigevano, "A review of entropy fixes as applied to Roe's linearization", Dipartimento di Ingegneria Aerospaziale, Politecnico di Milano, ca. 2001.
