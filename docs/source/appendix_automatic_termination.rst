Appendix: automatic termination (experimental)
==============================================

.. warning::

   The functionality described here is highly experimental. It is not part of the main branch, it has not been tested on the two-phase cases of the thesis, and none of the results in the thesis were obtained with it.

The main branch stops a nozzle simulation once the largest relative change of the flow variables between two iterations remains below a tolerance for a fixed number of iterations (see :doc:`model`). A check that does not depend on the mesh, combined with mesh sequencing, is only available on the branch ``automatic_termination``:

.. code-block:: bash

   git checkout automatic_termination

Background
----------

Earlier versions combined the check of the main branch with mesh sequencing: after every stop, the mesh was refined, until the solutions on two successive meshes agreed to within a second tolerance. The author found that the check became less strict with every refinement, since the change per iteration is proportional to the time step, which halves when the number of nodes doubles. For the cases of Berana et al., the finest meshes were therefore stopped after less than one acoustic transit of the nozzle, long before the steady state was reached, so that the agreement between successive meshes was overestimated. The mesh sequencing was consequently removed from the main branch, and the check was kept with this limitation stated.

Approach on the branch
----------------------

On the ``automatic_termination`` branch, the change per iteration is multiplied by the number of iterations in which an acoustic wave crosses the nozzle. The check thus estimates how much the solution would still change during one transit at its current rate, which, unlike the change per iteration, does not depend on the mesh. ``CONVERGENCE_TOLERANCE`` applies to this change per transit (default ``1e-4``), and ``CONVERGENCE_PATIENCE`` counts transits instead of iterations (default ``1``). The mesh sequencing keys are described in the documentation of that branch.

Open points
-----------

- The defaults are not yet justified. How close the stopped solution lies to the steady state depends on how slowly the last disturbances decay: on the coarsest meshes of the cases of Berana et al., the residual fell by one order of magnitude only every eight transits or so.
- On fine meshes, a transit takes tens of thousands of iterations, so that the run time of a converged mesh sequence is not yet known.
- The check has only been tested on the regression cases.

These points are left as a future recommendation.
