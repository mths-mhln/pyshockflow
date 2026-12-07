import warnings
import numpy as np
import fluid_properties.fluid_properties as FP

"""
Note to the reader: this method of extracting fluid properties is necessary 
to maintain the capability of using the ideal gas model. If fluidprop PropsSI
were to be used directly in the code, the ideal gas model would not be available. 
"""

class FluidIdeal():
    """
    Ideal Fluid Class, where thermodynamic properties and transformation are computed with ideal gas laws
    """
    def __init__(self, gmma, Rgas, mu = None):
        self.gmma = gmma
        self.Rgas = Rgas
        self.mu = mu

    def computeTemperature_p_rho(self, p, rho):
        return (p/rho)/self.Rgas

    def computeDensity_p_T(self, p, T):
        return p/self.Rgas/T

    def computePressure_rho_e(self, rho, e):
        return (self.gmma-1)*rho*e

    def computeInternalEnergy_p_rho(self, p, rho):
        return (p / (self.gmma - 1) / rho)

    def computeTotalInternalEnergy_Tt(self, Tt):
        return self.Rgas*Tt/(self.gmma-1)

    def computeEnthalpy_T(self, T):
        return self.gmma*self.Rgas*T/(self.gmma-1)

    def computeEntropy_p_rho(self, p, rho):
        return p/(rho**self.gmma)

    def computeTwoPhaseMask_p_rho(self, p, rho):
        """An ideal fluid is never two-phase, so the mask is False everywhere. Present
        so that the driver can call it for both fluid models without an if statement."""
        return np.zeros(np.shape(p), dtype=bool)

    def computeSoundSpeed_p_rho(self, p, rho, twoPhaseMask=None):
        """twoPhaseMask is not used, it is present to keep the same function
        signature as the real fluid."""
        return np.sqrt(self.gmma*p/rho)

    def computeMach_u_p_rho(self, u, p, rho):
        soundSpeed = self.computeSoundSpeed_p_rho(p, rho)
        return np.abs(u)/soundSpeed

    def computeQuality_p_rho(self, p, rho):
        """non-used inputs present for same reason as computeComprFactorZ_p_rho."""
        raise NotImplementedError("Two-phase flow is not supported for ideal fluids.")

    def computeComprFactorZ_p_rho(self, p, rho):
        """
        Includes rho since real fluids need this information. We want to achieve a simple 
        logic in driver.py. We can achieve this by naming the property extraction functions
        for ideal and real fluids the same, such that we can call a function, and it exists
        for both. However, the ideal fluid does not need the density to compute the 
        compressibility factor, but we still include it in the function signature to keep 
        the same function signature as the real fluid. This is why the density is still 
        present as an input.
        """
        if isinstance(p, np.ndarray):
            return 1+np.zeros_like(p)
        else:
            return 1

    def computeFunDerGamma_p_rho(self, p, rho):
        """Density present for same reason as computeComprFactorZ_p_rho."""
        if isinstance(p, np.ndarray):
            return 0.5*(self.gmma+1)+np.zeros_like(p)
        else:
            return 0.5*(self.gmma+1)

    def compute_gammapv_p_rho(self, p, rho):
        """Density present for same reason as computeComprFactorZ_p_rho."""
        if isinstance(p, np.ndarray):
            gmma_pv = np.zeros_like(p)+self.gmma
        else:
            gmma_pv = self.gmma
        return gmma_pv

    def computeDensityIsentropic_p1_p2_rho1(self, p1, p2, rho1):
        return rho1*(p2/p1)**(1/self.gmma)

    def computeTotalPressure_p_M(self, p, M):
        return p*(1+(self.gmma-1)/2*M**2)**(self.gmma/(self.gmma-1))

    def computeTotalTemperature_T_M(self, T, M):
        return T*(1+(self.gmma-1)/2*M**2)

    def computeTemperature_Tt_M(self, Tt, M):
        return Tt/(1+(self.gmma-1)/2*M**2)

    def computePressure_Pt_M(self, Pt, M):
        return Pt/((1+(self.gmma-1)/2*M**2)**(self.gmma/(self.gmma-1)))

    def computeMach_pt_p(self, pt, p):
        mach = np.sqrt( 2/(self.gmma-1) * ((pt/p)**((self.gmma-1)/self.gmma)-1) )
        return mach

    def computeInletQuantitiesTotal_pt_Tt(self, pressure, totPressure, totTemperature, direction):
        mach = self.computeMach_pt_p(totPressure, pressure)
        temperature = self.computeTemperature_Tt_M(totTemperature, mach)
        density = self.computeDensity_p_T(pressure, temperature)
        soundSpeed = self.computeSoundSpeed_p_rho(pressure, density)
        velocity = mach*soundSpeed*direction
        energy = self.computeInternalEnergy_p_rho(pressure, density)
        return density, velocity, energy

    def computeInletQuantitiesTotal_pt_Tt_velocity(self, velocity, totPressure, totTemperature):
        mach = np.abs(velocity)/self.computeSoundSpeed_p_rho(totPressure, self.computeDensity_p_T(totPressure, totTemperature))
        temperature = self.computeTemperature_Tt_M(totTemperature, mach)
        density = self.computeDensity_p_T(totPressure, temperature)
        pressure = self.computePressure_Pt_M(totPressure, mach)
        energy = self.computeInternalEnergy_p_rho(pressure, density)
        return density, pressure, energy

    def computeInletQuantitiesTotal_pt_Q(self, velocity, totPressure, quality):
        """non-used inputs present for same reason as computeComprFactorZ_p_rho."""
        raise NotImplementedError("Two-phase flow is not supported for ideal fluids.")

    def computeInletQuantitiesStatic_p_T(self, pressure, temperature):
        density = self.computeDensity_p_T(pressure, temperature)
        energy = self.computeInternalEnergy_p_rho(pressure, density)
        return density, energy

    def computeInletQuantitiesStatic_p_Q(self, pressure, quality):
        """non-used inputs present for same reason as computeComprFactorZ_p_rho."""
        raise NotImplementedError("Two-phase flow is not supported for ideal fluids.")

    def computeChiKappa_VinokurScheme_p_rho(self, p, rho):
        # Return arrays shaped like p, since the Roe-Vinokur flux indexes them per interface.
        chi = np.zeros_like(p, dtype=float)
        kappa = np.full_like(p, self.gmma - 1, dtype=float)
        return chi, kappa


class FluidReal():
    """
    Real Fluid Class, where thermodynamic properties and transformations are taken from coolprop
    """
    def __init__(self, fluid_name, fluid_library, fluid_property_extraction_method, print_error=True,
                 two_phase_sound_speed_model="hem", triple_point_clamp=False):
        """two_phase_sound_speed_model selects the sound speed of two-phase states, see
        computeSoundSpeed_p_rho: "hem" (default), "wood" or "brennen". triple_point_clamp
        sets states below the triple line to the triple-point pressure, see
        computePressure_rho_e."""
        self.fluid_name = fluid_name
        self.fluid_library = fluid_library
        if fluid_property_extraction_method.lower() == 'fluid':
            self.fluid = FP.fluid(fluid_library, fluid_name,  print_error=print_error)
        if fluid_property_extraction_method.lower() == 'abstractstate':
            self.fluid = FP.AbstractState(fluid_library, fluid_name)
        if fluid_property_extraction_method.lower() == 'abstractstate_v2':
            self.fluid = FP.AbstractState_v2(fluid_library, fluid_name)

        self.two_phase_sound_speed_model = two_phase_sound_speed_model.lower()
        if self.two_phase_sound_speed_model not in ("hem", "wood", "brennen"):
            raise ValueError(f"two_phase_sound_speed_model must be 'hem', 'wood' or 'brennen', got '{two_phase_sound_speed_model}'.")
        if self.two_phase_sound_speed_model == "brennen":
            # the coefficient of the liquid term of Brennen's formulation is fitted for CO2 only
            if fluid_name.lower() not in ("co2", "carbondioxide", "r744"):
                raise ValueError(f"The Brennen sound speed is only available for CO2, got '{fluid_name}'.")
            self.p_crit = FP.PropsSI("Pcrit", fluid_object=self.fluid)
        self.triple_point_clamp = triple_point_clamp

    # -------------------------------------------------------------
    # Cached methods
    # -------------------------------------------------------------
    # A number of methods are called frequently throughout the 

    def computeTemperature_p_rho(self, p, rho):
        T = FP.PropsSI('T', 'P', p, 'D', rho, self.fluid)
        return T

    def computeTemperature_p_Q(self, p, Q):
        T = FP.PropsSI('T', 'P', p, 'Q', Q, self.fluid)
        return T

    def computeTemperature_p_S(self, p, s):
        T = FP.PropsSI('T', 'P', p, 'S', s, self.fluid)
        return T

    def computeDensity_p_T(self, p, T):
        rho = FP.PropsSI('D', 'P', p, 'T', T, self.fluid)
        return rho

    def computeDensity_p_S(self, p, s):
        rho = FP.PropsSI('D', 'P', p, 'S', s, self.fluid)
        return rho

    def computeDensity_p_s(self, p, s):
        return FP.PropsSI('D', 'P', p, 'S', s, self.fluid)

    def computeDensity_p_h(self, p, h):
        return FP.PropsSI('D', 'P', p, 'H', h, self.fluid)

    def computePressure_rho_e(self, rho, e):
        p = FP.PropsSI('P', 'D', rho, 'U', e, self.fluid)
        # Triple-point clamp (optional): a state with less energy than the vapour-liquid state
        # of the same density at the triple-point pressure lies below the triple line, where
        # the EoS has no state; it gets the triple-point pressure. Its energy is kept, so p,
        # rho and e are inconsistent by the energy deficit.
        iNaN = np.flatnonzero(np.isnan(p)) if self.triple_point_clamp else []
        if len(iNaN):
            pTriple = FP.PropsSI("P", "T", FP.PropsSI("Ttriple", fluid_object=self.fluid), "Q", 0, self.fluid)
            below = e[iNaN] < self.computeInternalEnergy_p_rho(np.full(iNaN.size, pTriple), rho[iNaN])
            p[iNaN[below]] = pTriple
            if below.any():
                warnings.warn("Triple-point clamp active: pressure set to the triple-point pressure.")
        return p

    def computeInternalEnergy_p_rho(self, p, rho):
        e = FP.PropsSI('U', 'P', p, 'D', rho, self.fluid)
        return e

    def computeInternalEnergy_p_T(self, p, T):
        e = FP.PropsSI('U', 'P', p, 'T', T, self.fluid)
        return e

    def computeDensity_p_Q(self, p, Q):
        rho = FP.PropsSI('D', 'P', p, 'Q', Q, self.fluid)
        return rho

    def computeInternalEnergy_p_Q(self, p, Q):
        e = FP.PropsSI('U', 'P', p, 'Q', Q, self.fluid)
        return e

    def computeInternalEnergy_p_s(self, p, s):
        e = FP.PropsSI('U', 'P', p, 'S', s, self.fluid)
        return e

    def computeEntropy_p_rho(self, p, rho):
        s = FP.PropsSI('S', 'P', p, 'D', rho, self.fluid)
        return s

    def computeEntropy_p_T(self, p, T):
        s = FP.PropsSI('S', 'P', p, 'T', T, self.fluid)
        return s

    def computeEntropy_p_Q(self, p, Q):
        s = FP.PropsSI('S', 'P', p, 'Q', Q, self.fluid)
        return s

    def computeEnthalpy_p_rho(self, p, rho):
        h = FP.PropsSI('H', 'P', p, 'D', rho, self.fluid)
        return h

    def computeEnthalpy_p_T(self, p, T):
        return FP.PropsSI('H', 'P', p, 'T', T, self.fluid)

    def computeEnthalpy_p_Q(self, p, Q):
        h = FP.PropsSI('H', 'P', p, 'Q', Q, self.fluid)
        return h

    def computeEnthalpy_p_s(self, p, s):
        return FP.PropsSI('H', 'P', p, 'S', s, self.fluid)

    def computeQuality_p_rho(self, p, rho):
        Q = FP.PropsSI('Q', 'P', p, 'D', rho, self.fluid)
        return Q

    def computeTwoPhaseMask_p_rho(self, p: np.ndarray, rho: np.ndarray) -> np.ndarray:
        """Returns True where the state is two-phase."""
        # readers can find interpretation of the phase number in the CoolProp documentation:
        # https://coolprop.org/_static/doxygen/html/namespace_cool_prop.html#aa1ce7c368d1058004293708038241850a648039a97f7392876038eaf56cf91e95
        # under section "phases"
        phase = FP.PropsSI("Phase", "P", p, "D", rho, self.fluid)

        # if phase == 6, fluid is in two-phase region.
        return phase == 6

    def computeSoundSpeed_p_rho(self, p: np.ndarray, rho: np.ndarray, twoPhaseMask: np.ndarray = None) -> np.ndarray:
        """Sound speed of single-phase states from the EoS, and of two-phase states according
        to self.two_phase_sound_speed_model:
        - "hem": homogeneous equilibrium model, Eq. 29 of Cioffi et al.
        - "wood": homogeneous frozen model of Wood (1941), in which the bulk modulus of the
          mixture is the harmonic mean of those of the saturated phases, weighted with their
          volume fractions (Romei, PhD thesis, Eq. 4.24). It equals the HEM without the
          heat exchange between the phases, and is continuous at the saturated liquid line.
        - "brennen": Brennen (2005), in which only part of the liquid exchanges heat with the
          vapour, simplified for CO2 (Romei, PhD thesis, Eq. 4.26). As its sound speed tends
          to infinity at the saturated liquid line, it is limited to the sound speed of the
          saturated liquid, as Romei did.

        twoPhaseMask is optional: pass the mask of computeTwoPhaseMask_p_rho if it is
        already known for these states, to avoid computing the phase twice."""
        if twoPhaseMask is None:
            twoPhaseMask = self.computeTwoPhaseMask_p_rho(p, rho)
        mask_two_phase = twoPhaseMask

        # instantiate SOS array
        a = np.zeros_like(p)

        def _computeSoundSpeed_p_rho_single_phase(p: float, rho: float) -> float:
            a = FP.PropsSI("A", "P", p, "D", rho, self.fluid)      
            return a
        
        def _computeSoundSpeed_p_rho_two_phase(p: float, rho: float) -> float:
            T, y_V = FP.PropsSI(("T", "Q"), "P", p, "D", rho, self.fluid)
            y_L = 1 - y_V
            soundSpeed_L, rho_L, c_p_L = FP.PropsSI(("A", "D", "Cpmass"), "P", p, "Q", 0, self.fluid)
            soundSpeed_V, rho_V, c_p_V = FP.PropsSI(("A", "D", "Cpmass"), "P", p, "Q", 1, self.fluid)
            alpha_V = y_V * (rho/rho_V)
            alpha_L = y_L * (rho/rho_L)

            if self.two_phase_sound_speed_model == "brennen":
                # Romei, Eq. 4.26: the vapour behaves isothermally, the liquid is incompressible,
                # and a fraction alpha_V of the liquid evaporates with 2.1 (p/p_crit)^-0.566 for CO2.
                compressibility = (2.1 * alpha_L * alpha_V * self.p_crit**0.566 / p**1.566
                                   + alpha_V / p)
                return np.minimum((rho * compressibility)**(-0.5), soundSpeed_L)

            # 1/(rho a^2) of Wood (Romei, Eq. 4.24)
            compressibility = alpha_L / (rho_L * soundSpeed_L**2) + alpha_V / (rho_V * soundSpeed_V**2)

            if self.two_phase_sound_speed_model == "hem":
                # Central difference for ds/dp at constant Q
                ds_dp_cQ_L = (FP.PropsSI("S", "P", p + 1e3, "Q", 0, self.fluid) -
                                FP.PropsSI("S", "P", p - 1e3, "Q", 0, self.fluid)) / (2 * 1e3)
                ds_dp_cQ_V = (FP.PropsSI("S", "P", p + 1e3, "Q", 1, self.fluid) -
                                FP.PropsSI("S", "P", p - 1e3, "Q", 1, self.fluid)) / (2 * 1e3)
                # heat exchange between the phases, Eq. 29 of Cioffi et al.
                compressibility = compressibility + T * ((alpha_L * rho_L / c_p_L) * ds_dp_cQ_L**2 +
                                                         (alpha_V * rho_V / c_p_V) * ds_dp_cQ_V**2)

            return (rho * compressibility)**(-0.5)

        if mask_two_phase.any():
            a[mask_two_phase] = _computeSoundSpeed_p_rho_two_phase(p[mask_two_phase], rho[mask_two_phase])
        if (~mask_two_phase).any():
            a[~mask_two_phase] = _computeSoundSpeed_p_rho_single_phase(p[~mask_two_phase], rho[~mask_two_phase])
        return a

    def computeMach_u_p_rho(self, u, p, rho):
        soundSpeed = self.computeSoundSpeed_p_rho(p, rho)
        return np.abs(u)/soundSpeed

    def computeComprFactorZ_p_rho(self, p, rho):
        Z = FP.PropsSI('Z', 'P', p, 'D', rho, self.fluid)
        return Z

    def computeFunDerGamma_p_rho(self, p, rho):
        try:
            return FP.PropsSI("FUNDAMENTAL_DERIVATIVE_OF_GAS_DYNAMICS", "P", p, "D", rho, self.fluid)
        except:
            T = self.computeTemperature_p_rho(p, rho)
            try:
                Q = FP.PropsSI("Q", "T", T, "P", p, self.fluid)
            except:
                Q = 1

            G_liquid = FP.PropsSI("FUNDAMENTAL_DERIVATIVE_OF_GAS_DYNAMICS", "T", T, "Q", 0, self.fluid)
            G_vapor = FP.PropsSI("FUNDAMENTAL_DERIVATIVE_OF_GAS_DYNAMICS", "T", T, "Q", 1, self.fluid)

            G = (1 - Q) * G_liquid + Q * G_vapor
            return G

    def compute_gammapv_p_rho(self, p, rho):
        cp = FP.PropsSI("Cpmass", "P", p, "D", rho, self.fluid)
        cv = FP.PropsSI("Cvmass", "P", p, "D", rho, self.fluid)
        dp_drho_T = FP.PropsSI("d(P)/d(D)|T", "P", p, "D", rho, self.fluid)
        dp_dv_T = - rho**2 * dp_drho_T
        gmma_pv = -1/(p*rho) * cp/cv * dp_dv_T
        return gmma_pv

    def compute_gammapt_p_T(self, p, T):
        rho = FP.PropsSI("D", "P", p, "T", T, self.fluid)
        d_rho_dT_P = FP.PropsSI("d(D)/d(T)|P", "P", p, "T", T, self.fluid)
        dv_dT_P = - d_rho_dT_P / (rho**2)
        cp = FP.PropsSI("Cpmass", "P", p, "T", T, self.fluid)
        gamma_pT = 1 / (1 - p/cp*dv_dT_P)
        return gamma_pT

    def computeDynamicViscosity_p_rho(self, p: np.ndarray, rho: np.ndarray, twoPhaseMask: np.ndarray = None) -> np.ndarray:
        """twoPhaseMask is optional: pass the mask of computeTwoPhaseMask_p_rho if it is
        already known for these states, to avoid computing the phase twice."""
        if twoPhaseMask is None:
            twoPhaseMask = self.computeTwoPhaseMask_p_rho(p, rho)
        mask_two_phase = twoPhaseMask

        # instantiate viscosity array
        mu = np.zeros_like(p)

        def _computeDynamicViscosity_p_rho_single_phase(p: float, rho: float) -> float:
            mu = FP.PropsSI("V", "P", p, "D", rho, self.fluid)
            return mu

        def _computeDynamicViscosity_p_rho_two_phase(p: float, rho: float) -> float:
            y_V = FP.PropsSI("Q", "P", p, "D", rho, self.fluid)
            rho_V, mu_V = FP.PropsSI(("D", "V"), "P", p, "Q", 1, self.fluid)
            alpha_V = y_V * rho / rho_V
            mu_L = FP.PropsSI("V", "P", p, "Q", 0, self.fluid)
            mu_2phase = alpha_V * mu_V + (1-alpha_V) * (1+2.5*alpha_V) * mu_L
            return mu_2phase

        if mask_two_phase.any():
            mu[mask_two_phase] = _computeDynamicViscosity_p_rho_two_phase(p[mask_two_phase], rho[mask_two_phase])
        if (~mask_two_phase).any():
            mu[~mask_two_phase] = _computeDynamicViscosity_p_rho_single_phase(p[~mask_two_phase], rho[~mask_two_phase])

        return mu

    def computeMach_pt_p_gammapv(self, pt, p, gamma_pv):
        mach = np.sqrt(2/(gamma_pv-1) * ((pt/p)**((gamma_pv-1)/gamma_pv) - 1))
        return mach

    def computeInletQuantitiesTotal_pt_Tt(self, pressure, totPressure, totTemperature, direction):
        totalEntropy = self.computeEntropy_p_T(totPressure, totTemperature)
        # total conditions are by definition isentropic retardation of the flow, so isentropic 
        # conditions apply.
        density = self.computeDensity_p_s(pressure, totalEntropy)
        enthalpyTotal = self.computeEnthalpy_p_T(totPressure, totTemperature)
        enthalpyStatic = self.computeEnthalpy_p_rho(pressure, density)
        velocity = direction * np.sqrt(2 * (enthalpyTotal - enthalpyStatic))
        energy = self.computeInternalEnergy_p_rho(pressure, density)
        return density, velocity, energy

    def computeDensity_h_s(self, h, s):
        rho = FP.PropsSI('D', 'H', h, 'S', s, self.fluid)
        return rho

    def computePressure_h_s(self, h, s):
        P = FP.PropsSI("P", "H", h, "S", s, self.fluid)
        return P

    def computeInletQuantitiesTotal_pt_Tt_velocity(self, velocity, totPressure, totTemperature):
        totalEntropy = self.computeEntropy_p_T(totPressure, totTemperature)
        totalEnthalpy = self.computeEnthalpy_p_T(totPressure, totTemperature)
        # compute static enthalpy from total enthalpy and velocity
        staticEnthalpy = totalEnthalpy - 0.5*velocity**2
        density = self.computeDensity_h_s(staticEnthalpy, totalEntropy)
        pressure = self.computePressure_h_s(staticEnthalpy, totalEntropy)
        energy = self.computeInternalEnergy_p_rho(pressure, density)
        return density, pressure, energy

    def computeInletQuantitiesTotal_pt_Q(self, velocity, totPressure, staticQuality):
        """
        Static inlet state from the total pressure, the static vapour quality and the local
        velocity. The static pressure p solves h(pt, s(p, Q)) - h(p, Q) = u^2/2 with the secant
        method. The first point, p = pt, needs no property call (its residual is -u^2/2); the
        second is the incompressible estimate p = pt - rho u^2/2.
        """
        kineticEnergy = 0.5 * velocity**2
        # State at p = pt: the solution for u = 0, and the density for the first estimate.
        _, _, density, energy = FP.PropsSI(("H", "S", "D", "U"), "P", totPressure, "Q", staticQuality, self.fluid)
        if kineticEnergy == 0:
            return density, totPressure, energy

        pressurePrev, residualPrev = totPressure, -kineticEnergy
        pressure = totPressure - density * kineticEnergy
        for _ in range(20):
            enthalpy, entropy, density, energy = FP.PropsSI(("H", "S", "D", "U"), "P", pressure, "Q", staticQuality, self.fluid)
            residual = self.computeEnthalpy_p_s(totPressure, entropy) - enthalpy - kineticEnergy
            # the absolute floor lies above the round-off of h, which 1e-6 u^2/2 falls below at
            # small velocities; the secant would then divide by zero
            if abs(residual) < 1e-6 * kineticEnergy + 1e-9:
                break
            pressureNew = pressure - residual * (pressure - pressurePrev) / (residual - residualPrev)
            pressurePrev, residualPrev, pressure = pressure, residual, pressureNew
        return density, pressure, energy

    def computeInletQuantitiesStatic_p_T(self, pressure, temperature):
        density = self.computeDensity_p_T(pressure, temperature)
        energy = self.computeInternalEnergy_p_T(pressure, temperature)
        return density, energy

    def computeInletQuantitiesStatic_p_Q(self, pressure, quality):
        density = self.computeDensity_p_Q(pressure, quality)
        energy = self.computeInternalEnergy_p_Q(pressure, quality)
        return density, energy

    def computeChiKappa_VinokurScheme_p_rho(self, p, rho):
        e = FP.PropsSI("U", "P", p, "D", rho, self.fluid)
        dp_drho_econst = FP.PropsSI("d(P)/d(D)|U", "P", p, "D", rho, self.fluid)
        dp_de_rhoconst = FP.PropsSI("d(P)/d(U)|D", "P", p, "D", rho, self.fluid)
        chi = dp_drho_econst - e/rho * dp_de_rhoconst
        kappa = dp_de_rhoconst / rho
        return chi, kappa