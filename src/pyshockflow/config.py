import configparser
import os


class ConfigError(ValueError):
    """Raised when a config value is missing or invalid."""


class Config:
    def __init__(self, configFilePath: str = "input.ini"):
        if not os.path.exists(configFilePath):
            raise FileNotFoundError(
                f"Config file '{configFilePath}' not found. "
                f"Check path relative to cwd: {os.getcwd()}"
            )
        self.config_file = configFilePath
        self._parser = configparser.ConfigParser()
        self._parser.read(configFilePath)

        # perform input file verification checks
        self.inputFileCheck()


    # ---------------------------------------------------------------------------------------------------------
    # input extraction helper functions, also verify whether input is of correct type or within acceptable set
    # ---------------------------------------------------------------------------------------------------------
    
    def _get_int(
        self, 
        section: str, 
        key: str, 
        positive: bool = False, 
        default: int | None = None, 
        inputOptions: list[int] | None = None
        ) -> int:
        try:
            value =  self._parser.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError) as e:
            if default is not None:
                return default
            else:
                raise ValueError(
                f"{self.config_file} [{section}]: missing key '{key}'"
                ) from e  
        try:
            value = int(value)
        except:
            raise TypeError("Config option value cannot be converted to integer")
        
        if inputOptions is not None and value not in inputOptions:
            raise ConfigError(
                f"{self.config_file} [{section}]: '{key}' must be one of {inputOptions}, got '{value}'"
            )
        if positive and value < 0:
            raise ValueError(
                f"{self.config_file} [{section}]: '{key}' must be positive, got {value}"
            )
        return value


    def _get_float(
        self, 
        section: str, 
        key: str, 
        positive: bool = False, 
        default: float | None = None, 
        inputOptions: list[float] | None = None
        ) -> float:
        try:
            value =  self._parser.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError) as e:
            if default is not None:
                return default
            else:
                raise ValueError(
                f"{self.config_file} [{section}]: missing key '{key}'"
                ) from e  
        try:
            value = float(value)
        except:
            raise TypeError("Config option value cannot be converted to float")
        
        if inputOptions is not None and value not in inputOptions:
            raise ConfigError(
                f"{self.config_file} [{section}]: '{key}' must be one of {inputOptions}, got '{value}'"
            )
        if positive and value < 0:
            raise ValueError(
                f"{self.config_file} [{section}]: '{key}' must be positive, got {value}"
            )
        return value


    def _get_bool(
        self, 
        section: str, 
        key: str, 
        default: bool | None = None
        ) -> bool:
        try:
            value =  self._parser.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError) as e:
            if default is not None:
                return default
            else:
                raise ValueError(
                f"{self.config_file} [{section}]: missing key '{key}'"
                ) from e
        if value not in ["True", "False"]:
            raise ConfigError(
                f"{self.config_file} [{section}]: '{key}' must be one of {[True, False]}, got '{value}'"
            )
        value = True if value == "True" else False
        return value


    def _get_str(
        self, 
        section: str, 
        key: str, 
        lower: bool = False,
        default: str | None = None, 
        inputOptions: list[str] | None = None
        ) -> str:
        try:
            value =  self._parser.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError) as e:
            if default is not None:
                return default
            else:
                raise ValueError(
                f"{self.config_file} [{section}]: missing key '{key}'"
                ) from e            
        try:
            value = str(value)
        except:
            raise TypeError("Config option value cannot be converted to string")
        if lower:
            value = value.lower()
        if inputOptions is not None and value not in inputOptions:
            raise ConfigError(
                f"{self.config_file} [{section}]: '{key}' must be one of {inputOptions}, got '{value}'"
            )
        return value



    # ------------------------------------------------------------
    # check whether required inputs are present
    # ------------------------------------------------------------
    def inputFileCheck(self) -> None:
        """
        Three types of input verification are required. 
        1) verification that the necessary sections and keys are present in the config 
           file provided by the user based on the settings that are, and are not present.
        2) verification that the input values are of the correct type (int, float, bool, str)
        3) verification that the input values are within the acceptable set. This can be 
           a set of strings, or an acceptable range.
        
        Verification of these three are performed at different levels of the code. 
        (1) is performed in this method
        (2) is performed using the input type verification helpers specified above, 
            and through the use of the correct helper for each input parsing method, 
            which are specified below.
        (3) is performed in the input parsing methods below. 

        Hence the job of this method is purely to verify that the necessary sections and 
        keys are present in the input file for the analysis specified by the user. There is 
        some difficulty in doing so:
        a) some input options are only necessary for nozzle simulations, some input options 
        only for shocktube simulations. 
        b) some input options are conditionally required, when another input option is specified
        c) some input options are conditionally prohibited when another  input is specified

        The following method logic should be able to handle these situations.
        """
        # helper function
        # ===============
        def check_required_sections(required_sections: dict[str, list[str]]) -> None:
            """
            Check that all required sections and keys, specified in required_sections,
            are present in the config file. required_sections is a dictionary of form
            {"section": ["key1", "key2", ...]}
            """
            for section, keys in required_sections.items():
                if not self._parser.has_section(section):
                    raise ConfigError(f"{self.config_file}: missing section '{section}'")
                for key in keys:
                    if not self._parser.has_option(section, key):
                        raise ConfigError(f"{self.config_file} [{section}]: missing necessary setting in config file: '{key}'")

        def check_prohibited_keys(prohibited_sections: dict[str, list[str]], reason: str) -> None:
            """
            Check that none of the prohibited keys (specified in prohibited_sections) are
            present in the config file. prohibited_sections has the same shape as
            required_sections: {"section": ["key1", "key2", ...]}.
            `reason` is appended to the error message to explain why the key is forbidden.
            """
            for section, keys in prohibited_sections.items():
                for key in keys:
                    if self._parser.has_option(section, key):
                        raise ConfigError(
                            f"{self.config_file} [{section}]: '{key}' must not be specified "
                            f"when {reason}."
                        )   

        # specify required sections and keys for nozzle and shocktube simulations
        # =======================================================================
        requiredSectionsNKeysNozzle = {
            "GEOMETRY": ["EXPANSION_DEVICE_TYPE", "DEVICE_TOPOLOGY", "DEVICE_GEOMETRY_FILE_PATH"],
            "MESH": ["NUM_MESH_NODES"],
            "TIME": ["MAX_TIME"],
            "INITIAL CONDITIONS": ["INITIALIZATION"],
            "NUMERICS": ["INTERCELL_FLUX_SCHEME", "CFL_MAX"],
            "BOUNDARY CONDITIONS": ["BOUNDARY_CONDITION_LEFT", "BOUNDARY_CONDITION_RIGHT"],
            "FLUID": ["FLUID_NAME", "FLUID_MODEL_TYPE"],
            "OUTPUT": ["RESULTS_SUBDIRECTORY_NAME"]
            }
        requiredSectionsNKeysShocktube = {
            "GEOMETRY": ["EXPANSION_DEVICE_TYPE", "DEVICE_TOPOLOGY", "DEVICE_GEOMETRY_FILE_PATH"],
            "MESH": ["NUM_MESH_NODES"],
            "TIME": ["MAX_TIME"], 
            "INITIAL CONDITIONS": ["PRESSURE_LEFT", "PRESSURE_RIGHT", "VELOCITY_LEFT", "VELOCITY_RIGHT"],
            "NUMERICS": ["INTERCELL_FLUX_SCHEME", "CFL_MAX"],
            "BOUNDARY CONDITIONS": ["BOUNDARY_CONDITION_LEFT", "BOUNDARY_CONDITION_RIGHT"],
            "FLUID": ["FLUID_NAME", "FLUID_MODEL_TYPE"],
            "OUTPUT": ["RESULTS_SUBDIRECTORY_NAME"]
            }

        # check for presence of required sections and keys
        # ================================================
        # In order to split the logic into nozzle and shocktube simulations, we need to
        # extract the expansion device type from the config file. However, at this stage
        # we cannot know if that key is specified, hence we need to handle the device type
        # check separately. Yes we will check for presence of this key twice in that case
        # but I did not want to confuse the reader at first by not specifying the expansion
        # device type check in the lists above.
        if not self._parser.has_section("GEOMETRY"):
            raise ConfigError(f"{self.config_file}: missing section 'GEOMETRY'")
        if not self._parser.has_option("GEOMETRY", "EXPANSION_DEVICE_TYPE"):
            raise ConfigError(f"{self.config_file} [GEOMETRY]: missing necessary setting in config file: 'EXPANSION_DEVICE_TYPE'")

        # Now that we are sure the key is there, check for the required sections and keys
        # using the helper function created for it.
        expansion_device_type = self._get_str("GEOMETRY", "EXPANSION_DEVICE_TYPE")
        if expansion_device_type == "nozzle":
            check_required_sections(requiredSectionsNKeysNozzle)
        elif expansion_device_type == "shocktube":
            check_required_sections(requiredSectionsNKeysShocktube)

        # check common conditionally required inputs
        # ==========================================
        # there are a multitude of conditionally required inputs Some only applicable
        # to nozzle simulations, some only applicable to shocktube simulations, and some to both.
        # for common conditional requirements are stored in dictionaries according to the 
        # following format:
        # [
        #     ("section", "key", "value", {"section": ["key1", "key2", ...]}),
        #     ("section", "key", "value", {"section": ["key1", "key2", ...]}),
        #     ...
        # ]
        #
        # The first section is the section in which the conditional key resides. 
        # The conditional key is a required key, and the key, section and value are hence 
        # always specified. 
        # 
        # For the dictionary, the section is the section in which the conditionally required 
        # keys should reside to comply with the imposed format outlined in the input guidelines.
        # the key is the necessary key that should be present in the config file if the value 
        # of the required key in the first list in the input file carries a value = "value".

        condRequiredCommon = [
            ("MESH", "MESH_REFINEMENT_BOOL", [True],
                {"MESH": ["X_START_REFINEMENT", "X_END_REFINEMENT", "NUM_REFINEMENT_MESH_NODES"]}),

            ("NUMERICS", "INTERCELL_FLUX_SCHEME", ["roe", "roe_arabi", "roe_vinokur"],
                {"NUMERICS": ["ENTROPY_FIX_ACTIVE_BOOL"]}),

            ("NUMERICS", "MUSCL_RECONSTRUCTION_BOOL", [True],
                {"NUMERICS": ["MUSCL_RECONSTRUCTION_FLUX_LIMITER"]}),

            ("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_LEFT", ["inlet"],
                {"BOUNDARY CONDITIONS": ["INLET_CONDITIONS_TYPE", "INLET_CONDITIONS_VALUES"]}),

            ("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_LEFT", ["outlet"],
                {"BOUNDARY CONDITIONS": ["OUTLET_CONDITIONS_VALUES"]}),

            ("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT", ["inlet"],
                {"BOUNDARY CONDITIONS": ["INLET_CONDITIONS_TYPE", "INLET_CONDITIONS_VALUES"]}),

            ("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT", ["outlet"],
                {"BOUNDARY CONDITIONS": ["OUTLET_CONDITIONS_VALUES"]}),

            ("FLUID", "FLUID_MODEL_TYPE", ["ideal"],
                {"FLUID": ["FLUID_GAMMA", "GAS_R_CONSTANT"]}),

            ("FLUID", "FLUID_MODEL_TYPE", ["real"],
                {"FLUID": ["FLUID_LIBRARY"]}), 

            ("NUMERICS", "WALL_FRICTION_MODELLING_BOOL", [True],
                {"NUMERICS": ["DEVICE_SURFACE_ROUGHNESS"]})
        ]
        for section, key, trigger_values, required in condRequiredCommon: 
            if type(trigger_values[0]) == bool:
                if self._get_bool(section, key) in trigger_values:
                    check_required_sections(required)
            else:
                if self._get_str(section, key, lower=True) in trigger_values:
                    check_required_sections(required)

        # an outlier for the common conditionally required inputs is the fluid viscosity
        # which only must be specified if the user has WALL_FRICTION_MODELLING_BOOL = True
        # AND if FLUID_MODEL_TYPE = "ideal". This is handled below.
        if self.wallFrictionModellingBool() and self.fluidModelType() == "ideal":
            check_required_sections({"NUMERICS": ["FLUID_VISCOSITY"]})

        # Similarly, presence of the ENTROPY_FIX_COEFFICIENT is only required if the 
        # INTERCELL_FLUX_SCHEME is a Roe-family scheme AND if ENTROPY_FIX_ACTIVE_BOOL = True. 
        # This is handled below.
        if self.numericalScheme() in ["roe", "roe_arabi", "roe_vinokur"] and self.entropyFixActiveBool():
            check_required_sections({"NUMERICS": ["ENTROPY_FIX_COEFFICIENT"]})

        # The convergence check of a nozzle is optional (CONVERGENCE_CHECK_BOOL, default
        # False); its tolerance and patience are required if it is on, prohibited if not.
        convergenceKeys = {"NUMERICS": ["CONVERGENCE_TOLERANCE", "CONVERGENCE_PATIENCE"]}
        if self.convergenceCheckBool():
            check_required_sections(convergenceKeys)
        else:
            check_prohibited_keys(convergenceKeys, "CONVERGENCE_CHECK_BOOL is False or absent")

        # The width only applies to a planar device; an axisymmetric one is set by its radius.
        if self.deviceTopology() == "axissymmetric":
            check_prohibited_keys({"GEOMETRY": ["NOZZLE_WIDTH"]}, "DEVICE_TOPOLOGY is axissymmetric")
        else:
            self.nozzleWidth()  # raises if the width is not larger than zero

        # check expansion device specific conditionally required inputs
        # =============================================================
        # for both nozzle and shocktube simulations, there are some conditionally required
        # inputs that are specific to the expansion device type. They also require specific 
        # handling, which is dealt with below.
        if expansion_device_type == "nozzle":
            # The linear and isentropic_choked initializations start from the inlet total
            # state, so they need an inlet; the uniform initialization needs the initial
            # state to be fully specified by the user.
            bc_left  = self._get_str("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_LEFT", lower=True)
            bc_right = self._get_str("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT", lower=True)
            linear_init_pairs = [
                ("transparent", "inlet"), ("inlet", "transparent"),
                ("inlet", "outlet"),      ("outlet", "inlet"),
            ]
            initialization = self.nozzleInitialization()
            if initialization != "uniform" and (bc_left, bc_right) not in linear_init_pairs:
                raise ConfigError(
                    f"{self.config_file} [INITIAL CONDITIONS]: INITIALIZATION = '{initialization}' requires "
                    f"an inlet and an outlet or transparent boundary, got '{bc_left}' and '{bc_right}'. "
                    f"Use INITIALIZATION = uniform instead."
                )
            if initialization == "isentropic_choked" and self.fluidModelType() != "real":
                raise ConfigError(
                    f"{self.config_file} [INITIAL CONDITIONS]: INITIALIZATION = 'isentropic_choked' "
                    f"requires FLUID_MODEL_TYPE = real."
                )
            if initialization == "uniform":
                # user must specify inputs "PRESSURE", "VELOCITY", ("DENSITY" or "TEMPERATURE") in the config file
                # check "PRESSURE" and "VELOCITY"
                if self._parser.has_option("INITIAL CONDITIONS", "PRESSURE") is False:
                    raise ConfigError(
                        f"{self.config_file} [INITIAL CONDITIONS]: 'PRESSURE' must be specified "
                        f"when BOUNDARY_CONDITION_LEFT = '{bc_left}' and BOUNDARY_CONDITION_RIGHT = '{bc_right}'."
                        f"This pressure will be uniformally applied to the simulation domain to initialize the simulation"
                    )
                if self._parser.has_option("INITIAL CONDITIONS", "VELOCITY") is False:
                    raise ConfigError(
                        f"{self.config_file} [INITIAL CONDITIONS]: 'VELOCITY' must be specified "
                        f"when BOUNDARY_CONDITION_LEFT = '{bc_left}' and BOUNDARY_CONDITION_RIGHT = '{bc_right}'."
                        f"This velocity will be uniformally applied to the simulation domain to initialize the simulation"
                    )

                # check for presence of density or temperature. One of the two must be specified, but not both. 
                has_density     = self._parser.has_option("INITIAL CONDITIONS", "DENSITY")
                has_temperature = self._parser.has_option("INITIAL CONDITIONS", "TEMPERATURE")

                if has_density and has_temperature:
                    raise ConfigError(
                        f"{self.config_file} [INITIAL CONDITIONS]: DENSITY and TEMPERATURE "
                        f"may not both be specified; provide one or the other."
                    )
                if not has_density and not has_temperature:
                    raise ConfigError(
                        f"{self.config_file} [INITIAL CONDITIONS]: either DENSITY or TEMPERATURE "
                        f"must be specified."
                    )
            if ((bc_left, bc_right) not in linear_init_pairs):
                # user must specify mass flow direction for flow initialization, since it 
                # cannot be inferred from the boundary conditions.
                if self._parser.has_option("INITIAL CONDITIONS", "MASS_FLOW_DIRECTION") is False:
                    raise ConfigError(
                        f"{self.config_file} [INITIAL CONDITIONS]: 'MASS_FLOW_DIRECTION' must be specified "
                        f"when BOUNDARY_CONDITION_LEFT = '{bc_left}' and BOUNDARY_CONDITION_RIGHT = '{bc_right}'"
                    )

        elif expansion_device_type == "shocktube":
            # Exactly one of {DENSITY, TEMPERATURE} (left and right) must be specified alongside
            # If DENSITY is given, TEMPERATURE is prohibited, and vice versa.
            has_density     = all(self._parser.has_option("INITIAL CONDITIONS", k)
                                for k in ["DENSITY_LEFT", "DENSITY_RIGHT"])
            has_temperature = all(self._parser.has_option("INITIAL CONDITIONS", k)
                                for k in ["TEMPERATURE_LEFT", "TEMPERATURE_RIGHT"])

            if has_density and has_temperature:
                raise ConfigError(
                    f"{self.config_file} [INITIAL CONDITIONS]: DENSITY and TEMPERATURE "
                    f"may not both be specified; provide one or the other."
                )
            if not has_density and not has_temperature:
                raise ConfigError(
                    f"{self.config_file} [INITIAL CONDITIONS]: either DENSITY_LEFT/DENSITY_RIGHT "
                    f"or TEMPERATURE_LEFT/TEMPERATURE_RIGHT must be specified."
                )

        # check common conditionally prohibited inputs
        # ============================================
        # Mirror of condRequiredCommon. Format:
        # [
        #     ("section", "key", [trigger_values], {"section": ["key1", ...]}, "reason string"),
        #     ...
        # ]
        # A key in the config file is prohibited when the trigger key carries one of the listed values.
        condProhibitedCommon = [
            ("MESH", "MESH_REFINEMENT_BOOL", [False],
                {"MESH": ["X_START_REFINEMENT", "X_END_REFINEMENT", "NUM_REFINEMENT_MESH_NODES"]},
                "MESH_REFINEMENT_BOOL is False"),

            ("NUMERICS", "INTERCELL_FLUX_SCHEME", ["godunov"], 
                {"NUMERICS": ["ENTROPY_FIX_ACTIVE_BOOL", "ENTROPY_FIX_COEFFICIENT"]},
                "INTERCELL_FLUX_SCHEME is not a Roe-family scheme"),

            ("FLUID", "FLUID_MODEL_TYPE", ["ideal"],
                {"FLUID": ["FLUID_LIBRARY", "TWO_PHASE_SOUND_SPEED_MODEL", "TRIPLE_POINT_CLAMP_BOOL"]},
                "FLUID_MODEL_TYPE is 'ideal'"),

            ("FLUID", "FLUID_MODEL_TYPE", ["real"],
                {"FLUID": ["FLUID_GAMMA", "GAS_R_CONSTANT"]},
                "FLUID_MODEL_TYPE is 'real'"),

            ("NUMERICS", "WALL_FRICTION_MODELLING_BOOL", [False],
                {"NUMERICS": ["FLUID_VISCOSITY", "DEVICE_SURFACE_ROUGHNESS"]},
                "WALL_FRICTION_MODELLING_BOOL is False")
        ]
        for section, key, trigger_values, prohibited, reason in condProhibitedCommon:
            if type(trigger_values[0]) == bool:
                if self._get_bool(section, key) in trigger_values:
                    check_prohibited_keys(prohibited, reason)
            else:
                if self._get_str(section, key, lower=True) in trigger_values:
                    check_prohibited_keys(prohibited, reason)

        # boundary conditions require special handling
        # boundary condition cross-prohibitions (too entangled for the list format)
        bc_left  = self._get_str("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_LEFT", lower=True)
        bc_right = self._get_str("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT", lower=True)

        _inlet_keys  = {"BOUNDARY CONDITIONS": ["INLET_CONDITIONS_TYPE", "INLET_CONDITIONS_VALUES"]}
        _outlet_keys = {"BOUNDARY CONDITIONS": ["OUTLET_CONDITIONS_VALUES"]}

        if bc_left != "inlet" and bc_right != "inlet":
            check_prohibited_keys(_inlet_keys,  "Neither BOUNDARY_CONDITION_LEFT nor BOUNDARY_CONDITION_RIGHT is 'inlet'")
        elif bc_left != "outlet" and bc_right != "outlet":
            check_prohibited_keys(_outlet_keys,  "Neither BOUNDARY_CONDITION_LEFT nor BOUNDARY_CONDITION_RIGHT is 'outlet'")

        # in case of nozzle expansions, only the uniform initialization takes the initial
        # conditions PRESSURE, VELOCITY, DENSITY or TEMPERATURE. Shock tubes have no INITIALIZATION.
        if expansion_device_type == "nozzle" and self.nozzleInitialization() != "uniform":
            check_prohibited_keys(
                {"INITIAL CONDITIONS": ["PRESSURE", "VELOCITY", "DENSITY", "TEMPERATURE"]},
                "INITIALIZATION is not 'uniform'"
            )
        if expansion_device_type == "shocktube":
            check_prohibited_keys(
                {"INITIAL CONDITIONS": ["INITIALIZATION"], "NUMERICS": ["CONVERGENCE_CHECK_BOOL"]},
                "EXPANSION_DEVICE_TYPE is 'shocktube'"
            )

        # if boundary conditions are within the set ((inlet, outlet), (outlet, inlet), 
        # (inlet, transparent), (transparent, inlet)), the specification of MASS_FLOW_DIRECTION is prohibited, 
        # since it can be inferred from the boundary conditions.
        linear_init_pairs = [
            ("transparent", "inlet"), ("inlet", "transparent"),
            ("inlet", "outlet"),      ("outlet", "inlet"),
        ]
        if (bc_left, bc_right) in linear_init_pairs:
            check_prohibited_keys(
                {"INITIAL CONDITIONS": ["MASS_FLOW_DIRECTION"]},
                "BOUNDARY_CONDITION_LEFT and BOUNDARY_CONDITION_RIGHT are in the set "
                "((inlet, outlet), (outlet, inlet), (inlet, transparent), (transparent, inlet))"
                "MASS_FLOW_DIRECTION can be inferred from the boundary conditions and must not be specified."
            )

        return None

     

        

    # ------------------------------------------------------------
    # config file parsing functions for each section
    # ------------------------------------------------------------

    # [GEOMETRY]
    # ==========
    def expansionDeviceType(self) -> str:
        return self._get_str("GEOMETRY", "EXPANSION_DEVICE_TYPE", lower = True, inputOptions=["nozzle", "shocktube"])

    def deviceTopology(self) -> str:
        return self._get_str("GEOMETRY", "DEVICE_TOPOLOGY", lower = True, inputOptions=["planar", "axissymmetric"])

    def deviceGeometryFilePath(self) -> str:
        return self._get_str("GEOMETRY", "DEVICE_GEOMETRY_FILE_PATH")

    def nozzleWidth(self) -> float:
        """Width [m] of a planar device, normal to the plane of its contour; 1 m if absent."""
        width = self._get_float("GEOMETRY", "NOZZLE_WIDTH", default=1.0)
        if width <= 0:
            raise ConfigError(f"{self.config_file} [GEOMETRY]: 'NOZZLE_WIDTH' must be larger than zero, got {width}")
        return width



    # [MESH]
    # ======
    def numberOfMeshNodes(self) -> int:
        return self._get_int("MESH", "NUM_MESH_NODES", positive=True)

    def meshRefinementBool(self) -> bool:
        return self._get_bool("MESH", "MESH_REFINEMENT_BOOL", default=False)

    def refinementBoundaries(self) -> tuple[float, float]:
        start = self._get_float("MESH", "X_START_REFINEMENT")
        end = self._get_float("MESH", "X_END_REFINEMENT")
        return start, end

    def numberOfRefMeshNodes(self) -> int:
        return self._get_int("MESH", "NUM_REFINEMENT_MESH_NODES", positive=True)



    # [TIME]
    # ======
    def maxTime(self) -> float:
        return self._get_float("TIME", "MAX_TIME", positive=True)

    def timeSteppingMethod(self) -> str:
        return self._get_str("TIME", "TIME_STEPPING_METHOD", lower = True, inputOptions=["global", "local"], default = 'global')



    # [INITIAL CONDITIONS]
    # ====================
    # for shocktube simulations
    # -------------------------
    def initialDensityLeft(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "DENSITY_LEFT", positive=True)

    def initialDensityRight(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "DENSITY_RIGHT", positive=True)

    def initialTemperatureLeft(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "TEMPERATURE_LEFT", positive=True)

    def initialTemperatureRight(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "TEMPERATURE_RIGHT", positive=True)

    def initialVelocityLeft(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "VELOCITY_LEFT")

    def initialVelocityRight(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "VELOCITY_RIGHT")

    def initialPressureLeft(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "PRESSURE_LEFT", positive=True)

    def initialPressureRight(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "PRESSURE_RIGHT", positive=True)

    # for nozzle simulations
    # ---------------------
    def nozzleInitialization(self) -> str:
        """
        linear: static pressure linear in x between the inlet total pressure and the outlet,
            states on the isentrope of the inlet total state.
        uniform: PRESSURE, VELOCITY and DENSITY or TEMPERATURE in the whole domain.
        isentropic_choked: steady isentropic flow with the choked mass flow, i.e. the
            maximum mass flux on the isentrope of the inlet total state times the throat area.
        """
        return self._get_str("INITIAL CONDITIONS", "INITIALIZATION", lower = True,
                             inputOptions=["linear", "uniform", "isentropic_choked"])

    # for nozzle simulations with INITIALIZATION = uniform
    # ----------------------------------------------------
    def initialPressure(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "PRESSURE", positive=True)

    def initialVelocity(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "VELOCITY")

    def initialTemperature(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "TEMPERATURE", positive=True)

    def initialDensity(self) -> float:
        return self._get_float("INITIAL CONDITIONS", "DENSITY", positive=True)

    # for nozzle simulations w/ BC not in set ((inlet, outlet), (outlet, inlet), (inlet, transparent),
    # (transparent, inlet))
    # ------------------------------------------------------------------------------------------------
    def massFlowDirection(self) -> str:
        return self._get_int("INITIAL CONDITIONS", "MASS_FLOW_DIRECTION", inputOptions=[1, -1])
    # 1 indicating flow from left BC to right, -1 indicating flow from right BC to left
    
    
    
    


    # [NUMERICS]
    # ==========
    def numericalScheme(self) -> str:
        return self._get_str("NUMERICS", "INTERCELL_FLUX_SCHEME", lower = True, inputOptions=["godunov", "roe", "roe_arabi", "roe_vinokur"])

    def entropyFixActiveBool(self) -> bool:
        return self._get_bool("NUMERICS", "ENTROPY_FIX_ACTIVE_BOOL", default = False)

    def entropyFixCoefficient(self) -> float:
        return self._get_float("NUMERICS", "ENTROPY_FIX_COEFFICIENT", positive=True)

    def lowMachFixBool(self) -> bool:
        """Low-Mach fix of Rieper (2011) in the roe_arabi flux, see advection_roe.py."""
        return self._get_bool("NUMERICS", "LOW_MACH_FIX_BOOL", default = False)

    def MUSCLReconstructionBool(self) -> bool:
        return self._get_bool("NUMERICS", "MUSCL_RECONSTRUCTION_BOOL")

    def MUSCLReconstructionFluxLimiter(self) -> str:
        return self._get_str("NUMERICS", "MUSCL_RECONSTRUCTION_FLUX_LIMITER", lower = True, inputOptions=["van_albada", "van_leer", "min_mod", "superbee", "none"])

    def CFLMax(self) -> float:
            return self._get_float("NUMERICS", "CFL_MAX", positive=True)

    def wallFrictionModellingBool(self) -> bool:
        return self._get_bool("NUMERICS", "WALL_FRICTION_MODELLING_BOOL", default = False)

    def deviceSurfaceRoughness(self) -> float:
        return self._get_float("NUMERICS", "DEVICE_SURFACE_ROUGHNESS", positive=True, default=0.0)

    def fluidViscosity(self) -> float:
        return self._get_float("NUMERICS", "FLUID_VISCOSITY", positive=True)

    def convergenceCheckBool(self) -> bool:
        return self._get_bool("NUMERICS", "CONVERGENCE_CHECK_BOOL", default=False)

    def convergenceTolerance(self) -> float:
        """Largest change per acoustic transit (relative, of every fluid state variable) at convergence."""
        return self._get_float("NUMERICS", "CONVERGENCE_TOLERANCE", positive=True)

    def convergencePatience(self) -> float:
        """Acoustic transits for which the change per transit must stay below the tolerance."""
        return self._get_float("NUMERICS", "CONVERGENCE_PATIENCE", positive=True)



    

    # [BOUNDARY CONDITIONS]
    # =====================
    def boundaryConditions(self) -> tuple[str, str]:
        left = self._get_str("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_LEFT", lower = True, inputOptions=["inlet", "outlet", "transparent", "reflective", "periodic"])
        right = self._get_str("BOUNDARY CONDITIONS", "BOUNDARY_CONDITION_RIGHT", lower = True, inputOptions=["inlet", "outlet", "transparent", "reflective", "periodic"])
        return left, right

    def inletConditionsType(self) -> str:
        # Only total inlet conditions are supported. A nozzle is fed from a reservoir whose
        # total state is known, whereas its static inlet state depends on the solution.
        value = self._get_str("BOUNDARY CONDITIONS", "INLET_CONDITIONS_TYPE", lower = True)
        if value != "total":
            raise ConfigError(
                f"{self.config_file} [BOUNDARY CONDITIONS]: 'INLET_CONDITIONS_TYPE' must be "
                f"'total', got '{value}'. Static inlet conditions are not supported: specify the "
                f"total pressure together with the total temperature or the static vapour quality."
            )
        return value  # type: ignore[return-value]

    def inletConditionsValues(self) -> list[float]:
        BC_str = self._get_str("BOUNDARY CONDITIONS", "INLET_CONDITIONS_VALUES")
        try:
            values = [float(v.strip()) for v in BC_str.split(",")]
        except ValueError:
            raise ConfigError(
                f"{self.config_file} [BOUNDARY CONDITIONS]: 'INLET_CONDITIONS_VALUES' must be "
                f"comma-separated numbers, got '{BC_str}'"
            )
        expected = 2
        if len(values) != expected:
            raise ConfigError(
                f"{self.config_file} [BOUNDARY CONDITIONS]: 'INLET_CONDITIONS_VALUES' expects "
                f"{expected} values for '{self.inletConditionsType()}' conditions, "
                f"got {len(values)}"
            )
        return values

    def outletConditionsValues(self) -> float:
        return self._get_float("BOUNDARY CONDITIONS", "OUTLET_CONDITIONS_VALUES")



    # [FLUID]
    # =======
    def fluidName(self) -> str:
        return self._get_str("FLUID", "FLUID_NAME")

    def fluidModelType(self) -> str:
        return self._get_str("FLUID", "FLUID_MODEL_TYPE", lower = True, inputOptions=["ideal", "real"])

    def fluidGamma(self) -> float:
        return self._get_float("FLUID", "FLUID_GAMMA", positive=True)

    def gasRConstant(self) -> float:
        return self._get_float("FLUID", "GAS_R_CONSTANT", positive=True)

    def fluidLibrary(self) -> str:
        """
        options:
        FluidProp: ['StanMix', 'GasMix', 'PCP-SAFT', 'RefProp', 'qPCP-SAFT', 'HOGC-PCP-SAFT']
        CoolProp: ['CoolProp', 'REFPROP', 'HEOS'] *note that library CoolProp is the same as library HEOS
        HumidAir: ['Humid Air', 'Humid Air Mix']
        LuT: ['LuT']
        Feos: ['feos::HOGC-PCP-SAFT']
        """
        return self._get_str("FLUID", "FLUID_LIBRARY", inputOptions = [
            "StanMix", "GasMix", "PCP-SAFT", "RefProp", "qPCP-SAFT", "HOGC-PCP-SAFT",
            "CoolProp", "REFPROP", "HEOS",
            "Humid Air", "Humid Air Mix",
            "LuT",
            "feos::HOGC-PCP-SAFT"
        ])

    def fluidPropertyExtractionMethod(self) -> str:
        valid = {"fluid", "abstractstate", "abstractstate_v2"}
        value = self._get_str("FLUID", "FLUID_PROPERTY_EXTRACTION_METHOD", lower = True, default = "abstractstate_v2")
        if value not in valid:
            raise ConfigError(
                f"{self.config_file} [FLUID]: 'FLUID_PROPERTY_EXTRACTION_METHOD' "
                f"must be one of {valid}, got '{value}'"
            )
        return value

    def twoPhaseSoundSpeedModel(self) -> str:
        """Sound speed of two-phase states: 'hem' (default) or 'wood',
        see FluidReal.computeSoundSpeed_p_rho."""
        return self._get_str("FLUID", "TWO_PHASE_SOUND_SPEED_MODEL", lower = True,
                             inputOptions = ["hem", "wood"], default = "hem")

    def triplePointClampBool(self) -> bool:
        """Set states below the triple line to the triple-point pressure instead of failing,
        see FluidReal.computePressure_rho_e."""
        return self._get_bool("FLUID", "TRIPLE_POINT_CLAMP_BOOL", default = False)



    # [OUTPUT]
    # ========
    def resultsSubdirectoryName(self) -> str:
        return self._get_str("OUTPUT", "RESULTS_SUBDIRECTORY_NAME")

    def writeInterval(self) -> int:
        return self._get_int("OUTPUT", "WRITE_INTERVAL", default=250)

    def printInfoResidualsBool(self) -> bool:
        return self._get_bool("OUTPUT", "PRINT_INFO_RESIDUALS_BOOL", default=True)

    def overwriteResults(self) -> bool:
        return self._get_bool("OUTPUT", "OVERWRITE_RESULTS", default=False)