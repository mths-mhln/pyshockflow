import matplotlib.pyplot as plt
import pandas as pd

from pyshockflow.post_processing import (
    VandVSpec,
    generate_fluid_state_var_profile_figs,
    generate_expansion_thermoplot,
    compute_v_and_v_metrics,
    render_profile_video,
    render_expansion_thermoplot_video,
    generate_mesh_sequencing_convergence_fig,
    generate_residual_history_figs,
    show_figures,
)


# show fluid state variable profiles along nozzle against verification and validation data.
verificationData = VandVSpec(
    paths={
        "Pressure": (
            # "verification_data/lettieri/L1_smooth__pressure.csv",
            # "verification_data/lettieri/L5_smooth__pressure.csv",

            # "verification_data/lettieri/L1_friction__pressure.csv",
            # "verification_data/lettieri/L5_friction__pressure.csv",

            # "verification_data/petruccelli/P1_friction__pressure.csv",
            # "verification_data/petruccelli/P2_friction__pressure.csv",
            # "verification_data/petruccelli/P3_friction__pressure.csv",
            # "verification_data/petruccelli/P4_friction__pressure.csv",

            # "verification_data/berana/B1_friction__pressure.csv",
            # "verification_data/berana/B2_friction__pressure.csv",
            # "verification_data/berana/B3_friction__pressure.csv",

            # "verification_data/moby_dick/MD_20d__pressure.csv",            # legend: "Cioffi et al."
            # "verification_data/moby_dick/MD_20d__pressure_de_lorenzo.csv",  # legend: "De Lorenzo et al."
            
            # "verification_data/moby_dick/MD_120a__pressure.csv",           # legend: "Cioffi et al.
            # "verification_data/moby_dick/MD_120a__pressure_de_lorenzo.csv",  # legend: "De Lorenzo et al."

            # "verification_data/nakagawa/NA_6b__pressure_isentropic.csv",    # legend: "Cioffi et al. isentropic"
            # "verification_data/nakagawa/NA_6b__pressure_richardson.csv",    # legend: "Cioffi et al. Richardson"
            # "verification_data/nakagawa/NA_6b__pressure_friedel.csv",       # legend: "Cioffi et al. Friedel"
            # "verification_data/nakagawa/NA_6b__pressure_romei_rough.csv",   # legend: "Romei and Persico rough walls"
            # "verification_data/nakagawa/NA_6b__pressure_romei_smooth.csv",  # legend: "Romei and Persico smooth walls"

            # "verification_data/nakagawa/NA_7d__pressure_isentropic.csv",              # legend: "Cioffi et al. isentropic"
            # "verification_data/nakagawa/NA_7d__pressure_friedel.csv",                 # legend: "Cioffi et al. Friedel"
            # "verification_data/nakagawa/NA_7d__pressure_angielczyk_isentropic.csv",   # legend: "Angielczyk et al. isentropic"
            # "verification_data/nakagawa/NA_7d__pressure_angielczyk_friedel.csv",      # legend: "Angielczyk et al. Friedel"
            # "verification_data/nakagawa/NA_7d__pressure_angielczyk_dem.csv",          # legend: "Angielczyk et al. DEM"
            # "verification_data/nakagawa/NA_7d__pressure_angielczyk_dem0.csv",         # legend: "Angielczyk et al. DEM0"

            # "verification_data/nakagawa/NA_9b__pressure_isentropic.csv",    # legend: "Cioffi et al. isentropic"
            # "verification_data/nakagawa/NA_9b__pressure_richardson.csv",    # legend: "Cioffi et al. Richardson"
            # "verification_data/nakagawa/NA_9b__pressure_friedel.csv",       # legend: "Cioffi et al. Friedel"
            # "verification_data/nakagawa/NA_9b__pressure_romei_rough.csv",   # legend: "Romei and Persico rough walls"
            # "verification_data/nakagawa/NA_9b__pressure_romei_smooth.csv",  # legend: "Romei and Persico smooth walls"

            # "verification_data/zhu_elbel/ZE_2a__pressure_beattie_subsonic.csv",       # legend: "Cioffi et al. Beattie, subsonic"
            # "verification_data/zhu_elbel/ZE_2a__pressure_beattie_supersonic.csv",     # legend: "Cioffi et al. Beattie, supersonic"
            # "verification_data/zhu_elbel/ZE_2a__pressure_isentropic_subsonic.csv",    # legend: "Cioffi et al. isentropic, subsonic"
            # "verification_data/zhu_elbel/ZE_2a__pressure_isentropic_supersonic.csv",  # legend: "Cioffi et al. isentropic, supersonic"
            "verification_data/zhu_elbel/ZE_2a__pressure_richardson_subsonic.csv",    # legend: "Cioffi et al. Richardson, subsonic"
            # "verification_data/zhu_elbel/ZE_2a__pressure_groennerud_subsonic.csv",    # legend: "Cioffi et al. Groennerud, subsonic"

            # "verification_data/zhu_elbel/ZE_10a__pressure_beattie_subsonic.csv",       # legend: "Cioffi et al. Beattie, subsonic"
            # "verification_data/zhu_elbel/ZE_10a__pressure_beattie_supersonic.csv",     # legend: "Cioffi et al. Beattie, supersonic"
            # "verification_data/zhu_elbel/ZE_10a__pressure_isentropic_subsonic.csv",    # legend: "Cioffi et al. isentropic, subsonic"
            # "verification_data/zhu_elbel/ZE_10a__pressure_isentropic_supersonic.csv",  # legend: "Cioffi et al. isentropic, supersonic"
            "verification_data/zhu_elbel/ZE_10a__pressure_richardson_subsonic.csv",    # legend: "Cioffi et al. Richardson, subsonic"
            # "verification_data/zhu_elbel/ZE_10a__pressure_groennerud_subsonic.csv",    # legend: "Cioffi et al. Groennerud, subsonic"
        ),
        "Quality": (
            # "verification_data/lettieri/L1_friction__liquid_mass_fraction.csv",
            # "verification_data/lettieri/L5_friction__liquid_mass_fraction.csv",
        ),
        "Mach": (
            # "verification_data/petruccelli/P1_friction__mach.csv",
            # "verification_data/petruccelli/P3_friction__mach.csv",
        ),
    },
    legend_labels={
        "Pressure": (
            # "L1_smooth_verification",
            # "L5_smooth_verification",

            # "Lettieri L1 (friction) Cioffi et al.", 
            # "L5_friction_verification",

            # "P1_verification",
            # "P2_verification",
            # "P3_verification",
            # "P4_verification"

            # "B1_verification",
            # "B2_verification",
            # "B3_verification",

            # "Moby Dick Tammone et al.",
            # "Moby Dick De Lorenzo et al."

            # "NA_6b Cioffi et al. isentropic",
            # "NA_6b Cioffi et al. Richardson",
            # "NA_6b Cioffi et al. Friedel",
            # "NA_6b Romei and Persico rough walls",
            # "NA_6b Romei and Persico smooth walls",

            # "NA_7d Cioffi et al. isentropic",
            # "NA_7d Cioffi et al. Friedel",
            # "NA_7d Angielczyk et al. isentropic",
            # "NA_7d Angielczyk et al. Friedel",
            # "NA_7d Angielczyk et al. DEM",
            # "NA_7d Angielczyk et al. DEM0",

            # "NA_9b Cioffi et al. isentropic",
            # "NA_9b Cioffi et al. Richardson",
            # "NA_9b Cioffi et al. Friedel",
            # "NA_9b Romei and Persico rough walls",
            # "NA_9b Romei and Persico smooth walls",

            # "ZE_2a Cioffi et al. Beattie, subsonic",
            # "ZE_2a Cioffi et al. Beattie, supersonic",
            # "ZE_2a Cioffi et al. isentropic, subsonic",
            # "ZE_2a Cioffi et al. isentropic, supersonic",
            "ZE_2a Cioffi et al. Richardson, subsonic",
            # "ZE_2a Cioffi et al. Groennerud, subsonic",

            # "ZE_10a Cioffi et al. Beattie, subsonic",
            # "ZE_10a Cioffi et al. Beattie, supersonic",
            # "ZE_10a Cioffi et al. isentropic, subsonic",
            # "ZE_10a Cioffi et al. isentropic, supersonic",
            "ZE_10a Cioffi et al. Richardson, subsonic",
            # "ZE_10a Cioffi et al. Groennerud, subsonic",
        ),
    },
)

validationData = VandVSpec(
    paths={
        "Pressure": (
            # "validation_data/lettieri/L1_friction__pressure.csv",
            # "validation_data/lettieri/L5_friction__pressure.csv",
            # "validation_data/petruccelli/P1_friction__pressure.csv",
            # "validation_data/petruccelli/P2_friction__pressure.csv",
            # "validation_data/petruccelli/P3_friction__pressure.csv",
            # "validation_data/petruccelli/P4_friction__pressure.csv",
            # "validation_data/moby_dick/MD_20d__pressure.csv",               # legend: "Super Moby Dick"
            # "validation_data/moby_dick/MD_120a__pressure.csv",              # legend: "Super Moby Dick"
            # "validation_data/nakagawa/NA_6b__pressure.csv",                 # legend: "Nakagawa et al."
            # "validation_data/nakagawa/NA_7d__pressure.csv",                 # legend: "Nakagawa et al."
            # "validation_data/nakagawa/NA_9b__pressure.csv",                 # legend: "Nakagawa et al."
            "validation_data/zhu_elbel/ZE_2a__pressure.csv",                # legend: "Zhu and Elbel"
            "validation_data/zhu_elbel/ZE_10a__pressure.csv",               # legend: "Zhu and Elbel"
        ),
        "Quality": (
            # "validation_data/lettieri/L1_friction__liquid_mass_fraction.csv",
            # "validation_data/lettieri/L5_friction__liquid_mass_fraction.csv",
        ),
    },
    legend_labels={
        "Pressure": (
            # "L1_friction",
            # "Super Moby Dick",
            # "NA_6b Nakagawa et al.",
            # "NA_7d Nakagawa et al.",
            # "NA_9b Nakagawa et al.",
            "ZE_2a Zhu and Elbel",
            "ZE_10a Zhu and Elbel",
        ),
    },
)

fluidStateVarProfileFigs = generate_fluid_state_var_profile_figs(
    resultsFolders=[
        # "Results/lettieri/output_L1_smooth",
        # "Results/lettieri/output_L5_smooth",

        # "Results/lettieri/output_L1_friction",
        # "Results/lettieri/output_L1_friction",
        # "Results/lettieri/output_L5_friction",
        # "Results/petruccelli/output_P1",
        # "Results/petruccelli/output_P2",
        # "Results/petruccelli/output_P3",
        # "Results/petruccelli/output_P4",
        # "Results/berana/output_B1_sequencing",
        # "Results/berana/output_B1_sequencing",
        # "Results/berana/output_B1_200_09",
        # "Results/berana/output_B1_400_09",
        # "Results/berana/output_B1_800_09",
        # "Results/berana/output_B1_1600_09",
        # "Results/berana/output_B1",
        # "Results/berana/output_B2",
        # "Results/berana/output_B3",

        # "Results/petruccelli/output_P1_buffer",
        # "Results/petruccelli/output_P2_buffer",
        # "Results/petruccelli/output_P3_buffer",
        # "Results/petruccelli/output_P4_buffer",

        # "Results/petruccelli/output_P1_buffer_5_percent",
        # "Results/petruccelli/output_P2_buffer_5_percent",
        # "Results/petruccelli/output_P3_buffer_5_percent",
        # "Results/petruccelli/output_P4_buffer_5_percent",

        # "Results/lettieri/output_L1_smooth_5_percent",
        # "Results/lettieri/output_L5_smooth_5_percent",
        # "Results/lettieri/output_L1_friction_5_percent",
        # "Results/lettieri/output_L5_friction_5_percent",
        # "Results/petruccelli/output_P1_5_percent",
        # "Results/petruccelli/output_P2_5_percent",
        # "Results/petruccelli/output_P3_5_percent",
        # "Results/petruccelli/output_P4_5_percent",

        # "Results/lettieri/output_L1_smooth_0_percent_vel",
        # "Results/lettieri/output_L5_smooth_0_percent_vel",
        # "Results/lettieri/output_L1_friction_0_percent_vel",
        # "Results/lettieri/output_L5_friction_0_percent_vel",
        # "Results/petruccelli/output_P1_0_percent_vel",
        # "Results/petruccelli/output_P2_0_percent_vel",
        # "Results/petruccelli/output_P3_0_percent_vel",
        # "Results/petruccelli/output_P4_0_percent_vel",

        # "Results/petruccelli/output_P1_0_percent_vel_rough",
        # "Results/petruccelli/output_P2_0_percent_vel_rough",
        # "Results/petruccelli/output_P3_0_percent_vel_rough",
        # "Results/petruccelli/output_P4_0_percent_vel_rough",

        # "Results/nakagawa/output_NA_6b_global_rieper_contact_fix_heos_isentropic_choked_outlet",
        # "Results/nakagawa/output_NA_7d_global_rieper_contact_fix_heos_isentropic_choked_outlet",
        # "Results/nakagawa/output_NA_9b_global_rieper_contact_fix_heos_isentropic_choked_outlet",

        # "Results/moby_dick/output_MD_20d_global_rieper_contact_fix_heos",
        # "Results/moby_dick/output_MD_120a_global_rieper_contact_fix_heos",
        # "Results/moby_dick/output_MD_20d_smooth",
        # "Results/moby_dick/output_MD_120a",

        "Results/zhu_elbel/output_ZE_2a_global_rieper_contact_fix_heos_isentropic_choked_outlet",
        "Results/zhu_elbel/output_ZE_10a_global_rieper_contact_fix_heos_isentropic_choked_outlet",

        # "Results/CM-10.2"
    ],

    fluidStateVarNames=["Mach", "Velocity", "Pressure"],  # one figure per variable

    iterationIndexes=[
        -1, -1
    ],

    simulationLegendLabels=[
        # "L1 smooth",
        # "L5 smooth",

        # "Lettieri L1 (friction) PyShockFlow - initialization",
        # "Lettieri L1 (friction) PyShockFlow - final solution",
        # "L5 friction",
        # "P1 friction",
        # "P2 friction",
        # "P3 friction",
        # "P4 friction",
        # "B1 friction mesh sequencing",
        # "B1 friction 200",
        # "B1 friction 400",
        # "B1 friction 800",
        # "B1 friction 1600",
        # "B1 friction mesh sequencing",
        # "B1 friction mesh sequencing",
        # "B1 friction",
        # "B2 friction",
        # "B3 friction",

        # "L1 smooth 5 percent",
        # "L5 smooth 5 percent",
        # "L1 friction 5 percent",
        # "L5 friction 5 percent",
        # "P1 friction 5 percent",
        # "P2 friction 5 percent",
        # "P3 friction 5 percent",
        # "P4 friction 5 percent",

        # "L1 smooth 0 percent vel",
        # "L5 smooth 0 percent vel",
        # "L1 friction 0 percent vel",
        # "L5 friction 0 percent vel",
        # "P1 friction 0 percent vel",
        # "P2 friction 0 percent vel",
        # "P3 friction 0 percent vel",
        # "P4 friction 0 percent vel",

        # "P1 friction 0 percent vel rough",
        # "P2 friction 0 percent vel rough",
        # "P3 friction 0 percent vel rough",
        # "P4 friction 0 percent vel rough",

        # "NA_6b",
        # "NA_7d",
        # "NA_9b",

        # "MD_20d",
        # "MD_20d_smooth",
        # "MD_120a",

        "ZE_2a",
        "ZE_10a"
    ],

    verificationData=verificationData,
    validationData=validationData,
    showNozzleGeometry=True,
    showGhostNodes=True, 
    separatePlots=True,     # one figure per case, with the reference data of that case
    saveFigures=False
)
show_figures()


import matplotlib.pyplot as plt
from pyshockflow.post_processing import VandVSpec, generate_fluid_state_var_profile_figs, TNAVY



# folder = "Results/lettieri/output_L1_smooth"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],          # same run twice: initial field and converged solution
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],  # one figure per variable
#     iterationIndexes=[-1],                 # -1 = last stored iteration
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],         # any matplotlib colour; "0.55" is grey
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/lettieri/L1_smooth__pressure.csv", "LiquidMassFraction": "verification_data/lettieri/L1_friction__LiquidMassFraction.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)", "LiquidMassFraction": "Cioffi et al. (1D HEM)"},
#     ),
#     validationData=VandVSpec(
#         paths={"Pressure": "validation_data/lettieri/L1_friction__pressure.csv"},
#         legend_labels={"Pressure": "Lettieri et al. (experiment)"},
#     ),
#     showNozzleGeometry=True,   # blue nozzle shape with its own axis on the right
#     legendTitle="Case L1 (smooth)",     # bold legend header with a line under it
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()


# folder = "Results/lettieri/output_L1_friction"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],          # same run twice: initial field and converged solution
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],  # one figure per variable
#     iterationIndexes=[-1],                 # -1 = last stored iteration
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],         # any matplotlib colour; "0.55" is grey
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/lettieri/L1_friction__pressure.csv", "LiquidMassFraction": "verification_data/lettieri/L1_friction__LiquidMassFraction.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)", "LiquidMassFraction": "Cioffi et al. (1D HEM)"},
#     ),
#     validationData=VandVSpec(
#         paths={"Pressure": "validation_data/lettieri/L1_friction__pressure.csv"},
#         legend_labels={"Pressure": "Lettieri et al. (experiment)"},
#     ),
#     showNozzleGeometry=True,   # blue nozzle shape with its own axis on the right
#     legendTitle="Case L1 (friction)",     # bold legend header with a line under it
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()



# folder = "Results/lettieri/output_L5_smooth"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],          # same run twice: initial field and converged solution
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],  # one figure per variable
#     iterationIndexes=[-1],                 # -1 = last stored iteration
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],         # any matplotlib colour; "0.55" is grey
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/lettieri/L5_smooth__pressure.csv", "LiquidMassFraction": "verification_data/lettieri/L5_friction__LiquidMassFraction.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)", "LiquidMassFraction": "Cioffi et al. (1D HEM)"},
#     ),
#     validationData=VandVSpec(
#         paths={"Pressure": "validation_data/lettieri/L5_friction__pressure.csv"},
#         legend_labels={"Pressure": "Lettieri et al. (experiment)"},
#     ),
#     showNozzleGeometry=True,   # blue nozzle shape with its own axis on the right
#     legendTitle="Case L5 (smooth)",     # bold legend header with a line under it
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()



# folder = "Results/lettieri/output_L5_friction"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],          # same run twice: initial field and converged solution
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],  # one figure per variable
#     iterationIndexes=[-1],                 # -1 = last stored iteration
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],         # any matplotlib colour; "0.55" is grey
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/lettieri/L5_friction__pressure.csv", "LiquidMassFraction": "verification_data/lettieri/L5_friction__LiquidMassFraction.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)", "LiquidMassFraction": "Cioffi et al. (1D HEM)"},
#     ),
#     validationData=VandVSpec(
#         paths={"Pressure": "validation_data/lettieri/L5_friction__pressure.csv"},
#         legend_labels={"Pressure": "Lettieri et al. (experiment)"},
#     ),
#     showNozzleGeometry=True,   # blue nozzle shape with its own axis on the right
#     legendTitle="Case L5 (friction)",     # bold legend header with a line under it
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()

# MESH_SEQUENCING = False

# folder = f"Results/petruccelli/output_P1{'_sequencing' if MESH_SEQUENCING else ''}"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],  # one figure per variable
#     iterationIndexes=[-1],                 # -1 = last stored iteration
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/petruccelli/P1_friction__pressure.csv", "Mach": "verification_data/petruccelli/P1_friction__mach.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)", "Mach": "Cioffi et al. (1D HEM)"},
#     ),
#     showNozzleGeometry=True,
#     legendTitle="Case P1 (friction)",
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()


# folder = f"Results/petruccelli/output_P2{'_sequencing' if MESH_SEQUENCING else ''}"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],
#     iterationIndexes=[-1],
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/petruccelli/P2_friction__pressure.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)"},
#     ),
#     showNozzleGeometry=True,
#     legendTitle="Case P2 (friction)",
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()



# folder = f"Results/petruccelli/output_P3{'_sequencing' if MESH_SEQUENCING else ''}"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],
#     iterationIndexes=[-1],
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         paths={"Pressure": "verification_data/petruccelli/P3_friction__pressure.csv", "Mach": "verification_data/petruccelli/P3_friction__mach.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)", "Mach": "Cioffi et al. (1D HEM)"},
#     ),
#     showNozzleGeometry=True,
#     legendTitle="Case P3 (friction)",
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()


# folder = f"Results/petruccelli/output_P4{'_sequencing' if MESH_SEQUENCING else ''}"

# generate_fluid_state_var_profile_figs(
#     resultsFolders=[folder],
#     fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],
#     iterationIndexes=[-1],
#     simulationLegendLabels=["PyShockFlow, converged"],
#     simulationColors=[TNAVY],
#     simulationLineStyles=["-"],
#     verificationData=VandVSpec(
#         # two reference curves for one variable: drawn with different dash patterns
#         paths={"Pressure": ("verification_data/petruccelli/P4_friction__pressure.csv",
#                             "verification_data/petruccelli/P4_friction__pressure_HLL.csv")},
#         legend_labels={"Pressure": ("Cioffi et al. (1D HEM, Rusanov)", "Cioffi et al. (1D HEM, HLL)")},
#     ),
#     showNozzleGeometry=True,
#     legendTitle="Case P4 (friction)",
#     fontSize=14,
#     transparentLegend=0.6
# )
# show_figures()


# CASES = {
#     "P1": dict(
#         paths={"Pressure": "verification_data/petruccelli/P1_friction__pressure.csv",
#                "Mach":     "verification_data/petruccelli/P1_friction__mach.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)",
#                        "Mach":     "Cioffi et al. (1D HEM)"},
#     ),
#     "P2": dict(
#         paths={"Pressure": "verification_data/petruccelli/P2_friction__pressure.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)"},
#     ),
#     "P3": dict(
#         paths={"Pressure": "verification_data/petruccelli/P3_friction__pressure.csv",
#                "Mach":     "verification_data/petruccelli/P3_friction__mach.csv"},
#         legend_labels={"Pressure": "Cioffi et al. (1D HEM)",
#                        "Mach":     "Cioffi et al. (1D HEM)"},
#     ),
#     "P4": dict(
#         paths={"Pressure": ("verification_data/petruccelli/P4_friction__pressure.csv",
#                             "verification_data/petruccelli/P4_friction__pressure_HLL.csv")},
#         legend_labels={"Pressure": ("Cioffi et al. (1D HEM, Rusanov)",
#                                     "Cioffi et al. (1D HEM, HLL)")},
#     ),
# }

# SEQUENCING_COLOR = "#D1495B"   # any colour that contrasts with TNAVY

# for case, spec in CASES.items():
#     generate_fluid_state_var_profile_figs(
#         resultsFolders=[f"Results/petruccelli/output_{case}",
#                         f"Results/petruccelli/output_{case}_sequencing"],
#         fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],
#         iterationIndexes=[-1,-1],
#         simulationLegendLabels=["PyShockFlow, uniform mesh",
#                                 "PyShockFlow, mesh sequencing"],
#         simulationColors=[TNAVY, SEQUENCING_COLOR],
#         simulationLineStyles=["-", "--"],
#         verificationData=VandVSpec(
#             paths=spec["paths"],
#             legend_labels=spec["legend_labels"],
#         ),
#         showNozzleGeometry=True,
#         legendTitle=f"Case {case} (friction)",
#         fontSize=14,
#         transparentLegend=0.6,
#     )
#     show_figures()


# for case in ["B1", "B2", "B3"]:
#     generate_fluid_state_var_profile_figs(
#         resultsFolders=[f"Results/berana/output_{case}"],
#         fluidStateVarNames=["Pressure", "Mach", "LiquidMassFraction"],  # one figure per variable
#         simulationLegendLabels=["PyShockFlow"],     # ", N nodes" is appended per mesh
#         verificationData=VandVSpec(
#             paths={"Pressure": f"verification_data/berana/{case}_friction__pressure.csv"},
#             legend_labels={"Pressure": "Berana et al. (1D model)"},
#         ),
#         validationData=VandVSpec(
#             paths={"Pressure": f"validation_data/berana/{case}_pressure.csv"},
#             legend_labels={"Pressure": "Berana et al. (experiment)"},
#         ),
#         showNozzleGeometry=True,
#         legendTitle=f"Case {case}",
#         fontSize=14,
#         transparentLegend=0.6,
#         meshSequencing=True,
#         figureSize=(7.3, 3.5)                                   # one curve per mesh, light (coarse) to dark (fine)
#     )
#     show_figures()

# import pickle, numpy as np

# res = pickle.load(open("Results/berana/output_B1/Results.pik", "rb"))
# for snap in res["sequencingSnapshots"]:          # coarsest mesh first
#     m, s = snap["meshData"], snap["fluidState"]
#     mdot = (s["Density"] * s["Velocity"] * m["deviceAreaAtMeshNodes"])[1:-1]   # drop halo nodes
#     print(f'{m["numMeshNodes"]:6d} nodes: mass flow rate = {np.median(mdot):.5e} kg/s, '
#           f'variation along nozzle = {np.ptp(mdot)/abs(np.median(mdot)):.1e}')


# # change between successive meshes of the mesh sequencing, in all three norms and per variable,
# # and the residuals of the mass, momentum and energy equation over all meshes.
# beranaFolders = [f"Results/berana/output_{case}" for case in ["B1", "B2", "B3"]]
# generate_mesh_sequencing_convergence_fig(
#     resultsFolders=beranaFolders,
#     simulationLegendLabels=["B1", "B2", "B3"],
#     methods=("l1_norm", "l2_norm", "vertical"),
#     legendLocation="lower left",
# )
# generate_mesh_sequencing_convergence_fig(
#     resultsFolders=beranaFolders,
#     simulationLegendLabels=["B1", "B2", "B3"],
#     perVariable=True,
#     legendLocation="lower left",
# )
# generate_residual_history_figs(resultsFolders=beranaFolders)
# show_figures()


# pressureAnimation = generate_fluid_state_var_profile_animation_plotly(
#     results_folder="Results/lettieri/output_L5_friction_debug_3",
#     fluid_state_var_name="Pressure",
#     show_ghost_nodes=True,
#     interval=1,
#     show_unconverged_nodes=True,
# )
# pressureAnimation.show()
# show_figures()

# render_profile_video("Results/berana/output_B1", ["Pressure"], speed=0.25)
# render_profile_video("Results/berana/output_B3", ["Pressure"], speed=0.25)
# render_profile_video("Results/berana/output_B1_sequencing", ["Pressure"], speed=0.25)

# render_profile_video("Results/nakagawa/output_NA_6b", ["Pressure"], speed=0.25)
# render_profile_video("Results/nakagawa/output_NA_7d", ["Pressure"], speed=0.25)
# render_profile_video("Results/nakagawa/output_NA_9b", ["Pressure"], speed=0.25)

# render_profile_video(
#     results_folder="Results/moby_dick/output_MD_120a_global_rieper_contact_fix_heos",
#     fluid_state_var_names=["Pressure", "Density", "Mach", "LiquidMassFraction", "Velocity"],
#     speed=0.05,
#     start_iteration=0,
#     stop_iteration=-1,
#     show_phases=True)
# render_expansion_thermoplot_video(
#     results_folder="Results/moby_dick/output_MD_120a_global_rieper_contact_fix_heos",
#     thermoplot_config_file_path="inputs/thermoplot/water.ini",
#     zoom=True,
#     speed=0.05,
#     start_iteration=0,
#     stop_iteration=-1)

# for case in ["NA_6b", "NA_7d", "NA_9b"]:
#     resultsFolder = f"Results/nakagawa/output_{case}_global_rieper_contact_fix_heos_isentropic_choked_outlet"
#     render_profile_video(
#         results_folder=resultsFolder,
#         fluid_state_var_names=["Pressure", "Density", "Mach", "LiquidMassFraction", "Velocity"],
#         speed=0.05,
#         start_iteration=0,
#         stop_iteration=-1,
#         show_phases=True)
#     render_expansion_thermoplot_video(
#         results_folder=resultsFolder,
#         thermoplot_config_file_path="inputs/thermoplot/CO2.ini",
#         zoom=True,
#         speed=0.05,
#         start_iteration=0,
#         stop_iteration=-1)

# for case in ["ZE_2a", "ZE_10a"]:
#     resultsFolder = f"Results/zhu_elbel/output_{case}_global_rieper_contact_fix_heos_isentropic_choked_outlet"
#     render_profile_video(
#         results_folder=resultsFolder,
#         fluid_state_var_names=["Pressure", "Density", "Mach", "LiquidMassFraction", "Velocity"],
#         speed=0.05,
#         start_iteration=52250,
#         stop_iteration=-1,
#         show_phases=True)
#     render_expansion_thermoplot_video(
#         results_folder=resultsFolder,
#         thermoplot_config_file_path="inputs/thermoplot/R134a.ini",
#         zoom=True,
#         speed=0.05,
#         start_iteration=52250,
#         stop_iteration=-1)
    
# resultsFolder = "Results/zhu_elbel/output_ZE_2a_global_rieper_contact_fix_heos_isentropic_choked_outlet"
# render_profile_video(
#     results_folder=resultsFolder,
#     fluid_state_var_names=["Pressure", "Density", "Mach", "LiquidMassFraction", "Velocity"],
#     speed=0.05,
#     start_iteration=52250,
#     stop_iteration=-1,
#     show_phases=True)
# render_expansion_thermoplot_video(
#     results_folder=resultsFolder,
#     thermoplot_config_file_path="inputs/thermoplot/R134a.ini",
#     zoom=True,
#     speed=0.05,
#     start_iteration=52250,
#     stop_iteration=-1)

resultsFolder = "Results/zhu_elbel/output_ZE_10a_global_rieper_contact_fix_heos_isentropic_choked_outlet"
render_profile_video(
    results_folder=resultsFolder,
    fluid_state_var_names=["Pressure", "Density", "Mach", "LiquidMassFraction", "Velocity"],
    speed=0.05,
    start_iteration=0,
    stop_iteration=-1,
    show_phases=True)
render_expansion_thermoplot_video(
    results_folder=resultsFolder,
    thermoplot_config_file_path="inputs/thermoplot/R134a.ini",
    zoom=True,
    speed=0.05,
    start_iteration=0,
    stop_iteration=-1)

# render_profile_video("Results/moby_dick/output_MD_120a", ["Pressure"], speed=0.25)



# fluidStateVarProfileFigs = generate_fluid_state_var_profile_plotly(
#     results_folders= [
#         # "Results/lettieri/output_L1_smooth",
#         # "Results/lettieri/output_L1_friction",
#         # "Results/lettieri/output_L5_smooth",
#         # "Results/lettieri/output_L5_friction",
#         # "Results/petruccelli/output_P1",
#         "Results/petruccelli/output_P2",
#         # "Results/petruccelli/output_P3",
#         # "Results/petruccelli/output_P4",
#         # "Results/berana/output_B1",
#         # "Results/berana/output_B2",
#         # "Results/berana/output_B3",
#     ],
#     fluid_state_var_names=["Pressure", "Mach", "Velocity", "Density", "Temperature", "Entropy"],
#     iteration_indexes=[
#         -1
#     ],
#     simulation_legend_labels=[
#         # "L1 smooth", 
#         # "L1 friction", 
#         # "L5 smooth",
#         # "L5 friction",
#         # "P1 friction",
#         # "P2 friction",
#         "P2 smooth",
#         # "P3 friction",
#         # "P4 friction",
#         # "B1 friction",
#         # "B2 friction",
#         # "B3 friction"
#     ],
#     verification_data=verificationData,
#     validation_data=validationData,
#     show_nozzle_geometry=True,
#     show_ghost_nodes=True
# )
# for fig in fluidStateVarProfileFigs:
#     fig.show()
# # show_figures()





# compute v and v metrics for the simulation results:
# v_and_v_metrics = compute_v_and_v_metrics(
#     resultsFolders= [
#         # "Results/lettieri/output_L1_smooth",
#         # "Results/lettieri/output_L5_smooth",

#         # "Results/lettieri/output_L1_friction",
#         # "Results/lettieri/output_L5_friction",
#         # "Results/petruccelli/output_P1",
#         # "Results/petruccelli/output_P2",
#         # "Results/petruccelli/output_P3",
#         # "Results/petruccelli/output_P4",
#         # "Results/berana/output_B1",
#         # "Results/berana/output_B2",
#         # "Results/berana/output_B3",

#         # "Results/lettieri/output_L1_smooth_5_percent",
#         # "Results/lettieri/output_L5_smooth_5_percent",
#         # "Results/lettieri/output_L1_friction_5_percent",
#         # "Results/lettieri/output_L5_friction_5_percent",
#         # "Results/petruccelli/output_P1_5_percent",
#         # "Results/petruccelli/output_P2_5_percent",
#         # "Results/petruccelli/output_P3_5_percent",
#         # "Results/petruccelli/output_P4_5_percent",

#         # "Results/lettieri/output_L1_smooth_0_percent_vel",
#         # "Results/lettieri/output_L5_smooth_0_percent_vel",
#         # "Results/lettieri/output_L1_friction_0_percent_vel",
#         # "Results/lettieri/output_L5_friction_0_percent_vel",
#         # "Results/petruccelli/output_P1_0_percent_vel",
#         # "Results/petruccelli/output_P2_0_percent_vel",
#         # "Results/petruccelli/output_P3_0_percent_vel",
#         # "Results/petruccelli/output_P4_0_percent_vel",

#         # "Results/petruccelli/output_P1_0_percent_vel_rough",
#         # "Results/petruccelli/output_P2_0_percent_vel_rough",
#         # "Results/petruccelli/output_P3_0_percent_vel_rough",
#         # "Results/petruccelli/output_P4_0_percent_vel_rough",
#     ],
#     fluidStateVarNames=["Pressure", "Mach"],
#     verificationData=verificationData,
#     # validationData=validationData
# )


# plot the expansion path on top of a thermodynamic diagram.
fig = generate_expansion_thermoplot(
    resultsFolders= [
        # "Results/lettieri/output_L1_smooth",
        # "Results/lettieri/output_L5_smooth",

        # "Results/lettieri/output_L1_friction",
        # "Results/lettieri/output_L5_friction",
        # "Results/petruccelli/output_P1",
        # "Results/petruccelli/output_P2",
        # "Results/petruccelli/output_P3",
        # "Results/petruccelli/output_P4",
        # "Results/berana/output_B1",
        # "Results/berana/output_B2",
        # "Results/berana/output_B3",

        # "Results/lettieri/output_L1_smooth_5_percent",
        # "Results/lettieri/output_L5_smooth_5_percent",
        # "Results/lettieri/output_L1_friction_5_percent",
        # "Results/lettieri/output_L5_friction_5_percent",
        # "Results/petruccelli/output_P1_5_percent",
        # "Results/petruccelli/output_P2_5_percent",
        # "Results/petruccelli/output_P3_5_percent",
        # "Results/petruccelli/output_P4_5_percent",

        # "Results/lettieri/output_L1_smooth_0_percent_vel",
        # "Results/lettieri/output_L5_smooth_0_percent_vel",
        # "Results/lettieri/output_L1_friction_0_percent_vel",
        # "Results/lettieri/output_L5_friction_0_percent_vel",
        # "Results/petruccelli/output_P1_0_percent_vel",
        # "Results/petruccelli/output_P2_0_percent_vel",
        # "Results/petruccelli/output_P3_0_percent_vel",
        # "Results/petruccelli/output_P4_0_percent_vel",

        # "Results/petruccelli/output_P1_0_percent_vel_rough",
        # "Results/petruccelli/output_P2_0_percent_vel_rough",
        # "Results/petruccelli/output_P3_0_percent_vel_rough",
        # "Results/petruccelli/output_P4_0_percent_vel_rough",

        # "Results/nakagawa/output_NA_6b_global_rieper_contact_fix_heos_isentropic_choked",
        "Results/nakagawa/output_NA_7d_global_rieper_contact_fix_heos_isentropic_choked",
        # "Results/nakagawa/output_NA_9b",

        # "Results/moby_dick/output_MD_20d_smooth",
        # "Results/moby_dick/output_MD_120a",

        # "Results/zhu_elbel/output_ZE_2a",
        # "Results/zhu_elbel/output_ZE_10a",

        # "Results/CM-10.2"
    ],
    iterationIndexes=[
        # -1, -1,  # Smooth
        -1
        # -1, -1, -1, -1, -1, -1, -1, -1,  # 5 percent
        # -1, -1, -1, -1, -1, -1, -1, -1,  # 0 percent velocity
        # -1, -1, -1, -1,  # 0 percent velocity + rough
    ],
    simulationLegendLabels=[
        # "L1 smooth",
        # "L5 smooth",

        # "L1 friction",
        # "L5 friction",
        # "P1 friction",
        # "P2 friction",
        # "P3 friction",
        # "P4 friction",
        # "B1 friction",
        # "B2 friction",
        # "B3 friction",

        # "L1 smooth 5 percent",
        # "L5 smooth 5 percent",
        # "L1 friction 5 percent",
        # "L5 friction 5 percent",
        # "P1 friction 5 percent",
        # "P2 friction 5 percent",
        # "P3 friction 5 percent",
        # "P4 friction 5 percent",

        # "L1 smooth 0 percent vel",
        # "L5 smooth 0 percent vel",
        # "L1 friction 0 percent vel",
        # "L5 friction 0 percent vel",
        # "P1 friction 0 percent vel",
        # "P2 friction 0 percent vel",
        # "P3 friction 0 percent vel",
        # "P4 friction 0 percent vel",

        # "P1 friction 0 percent vel rough",
        # "P2 friction 0 percent vel rough",
        # "P3 friction 0 percent vel rough",
        # "P4 friction 0 percent vel rough",

        # "NA_6b",
        # "NA_7d",
        # "NA_9b",

        # "MD_20d_smooth",
        # "MD_120a",

        # "ZE_2a",
        # "ZE_10a"
    ],
    thermoplotConfigFilePath="inputs/thermoplot/CO2.ini", 
    showGhostNodes = True, 
    separatePlots = True
    )
show_figures()


# # plot the expansion path on top of a thermodynamic diagram.
# fig = generate_expansion_thermoplot_plotly(
#     results_folders= [
#         # "Results/lettieri/output_L1_smooth",
#         # "Results/lettieri/output_L1_friction",
#         # "Results/lettieri/output_L5_smooth",
#         # "Results/lettieri/output_L5_friction",
#         # "Results/petruccelli/output_P1",
#         # "Results/petruccelli/output_P2",
#         "Results/petruccelli/output_P3",
#         # "Results/petruccelli/output_P4",
#         # "Results/berana/output_B1",
#         # "Results/berana/output_B2",
#         # "Results/berana/output_B3",
#     ],
#     iteration_indexes=[
#         -1
#     ],
#     legend_labels=[
#         # "L1 smooth", 
#         # "L1 friction", 
#         # "L5 smooth",
#         # "L5 friction",
#         # "P1 friction",
#         # "P2 friction",
#         "P3 friction",
#         # "P4 friction",
#         # "B1 friction", 
#         # "B2 friction",
#         # "B3 friction"
#     ],
#     thermoplot_config_file_path="inputs/thermoplot/CO2.ini", 
#     show_ghost_nodes = True
#     )
# fig.show()

    