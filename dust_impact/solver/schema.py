# -*- coding: utf-8 -*-
"""
Declarative validation schemas for DustImpact 3D PIC simulation configuration.
Uses Pydantic v2 for strong typing, range verification, strict field validation,
and automated JSON Schema generation.
"""

from typing import List, Optional, Literal, Union, Any, Annotated
from pydantic import (
    BaseModel,
    Field,
    ConfigDict,
    field_validator,
    model_validator,
    ValidationError
)

__all__ = [
    "StrictBaseModel",
    "SpisSpacecraftSchema",
    "SpisAntennaSchema",
    "SpisGeometrySchema",
    "AnalyticalSpacecraftPartSchema",
    "AnalyticalAntennaSchema",
    "AnalyticalGeometrySchema",
    "GeometrySchema",
    "VTKFilesSchema",
    "TogglesSchema",
    "ImpactSchema",
    "PhysicsSchema",
    "NumericSchema",
    "PlottingSchema",
    "SimulationConfigSchema",
    "format_validation_error",
]


class StrictBaseModel(BaseModel):
    """Base model that forbids unknown fields to prevent typos."""
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_default=True,
        validate_assignment=True
    )


class SpisSpacecraftSchema(StrictBaseModel):
    weighting_file: str = Field(
        "inputs/spis_Vw_body.vtk",
        description="Path to spacecraft Ramo-Shockley weighting potential VTK file"
    )
    surface_mesh_file: str = Field(
        "",
        description="Optional path to explicit surface mesh file (Gmsh, STL, VTK)"
    )
    voltage_V: Optional[float] = Field(
        None,
        description="Potential of spacecraft body [V]; ignored when background_potential_file is given (taken from the SPIS background)"
    )
    capacitance_F: Optional[Annotated[float, Field(ge=0.0)]] = Field(
        None,
        description="Spacecraft capacitance to ground of the readout (amplifier, cables, stray) [F]; used only with "
                    "toggles.enable_floating_spacecraft, where the vacuum capacitance matrix of all conductors is added "
                    "(default 0)"
    )
    resistance_Ohm: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Spacecraft bias resistance to its bias potential voltage_V [Ohm]; used only with "
                    "toggles.enable_floating_spacecraft (default: no leakage)"
    )


class SpisAntennaSchema(StrictBaseModel):
    weighting_file: str = Field(
        ...,
        description="Path to antenna weighting potential VTK file"
    )
    voltage_V: Optional[float] = Field(
        None,
        description="Antenna bias potential [V]; ignored when background_potential_file is given (taken from the SPIS background)"
    )
    capacitance_F: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Antenna input capacitance [F]"
    )
    resistance_Ohm: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Antenna input resistance [Ohm]"
    )


class SpisGeometrySchema(StrictBaseModel):
    background_potential_file: str = Field(
        "inputs/spis_V_bg.vtk",
        description="VTK file with ambient electrostatic background potential"
    )
    spacecraft: SpisSpacecraftSchema = Field(
        default_factory=SpisSpacecraftSchema,
        description="Spacecraft body weighting field and mesh"
    )
    antennas: List[Union[SpisAntennaSchema, str]] = Field(
        default_factory=lambda: [
            SpisAntennaSchema(weighting_file="inputs/spis_Vw_ant1.vtk"),
            SpisAntennaSchema(weighting_file="inputs/spis_Vw_ant2.vtk"),
            SpisAntennaSchema(weighting_file="inputs/spis_Vw_ant3.vtk"),
        ],
        description="List of antenna definitions or VTK file paths"
    )
    weighting_threshold: Annotated[float, Field(gt=0.0, le=1.0)] = Field(
        0.85,
        description="Conductor voxelization threshold from weighting potential (0.0 < threshold <= 1.0)"
    )
    spacecraft_weighting_file: Optional[str] = None
    spacecraft_surface_mesh_file: Optional[str] = None
    antenna_weighting_files: Optional[List[str]] = None

    @field_validator("antennas", mode="before")
    @classmethod
    def _normalize_antennas(cls, v: Any) -> Any:
        if isinstance(v, list):
            res = []
            for item in v:
                if isinstance(item, str):
                    res.append({"weighting_file": item})
                else:
                    res.append(item)
            return res
        return v


class AnalyticalSpacecraftPartSchema(StrictBaseModel):
    type: Literal["sphere", "box", "cube", "cylinder", "composite"] = Field(
        "sphere",
        description="Geometric primitive shape"
    )
    center: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="Center coordinates [x0, y0, z0] in meters"
    )
    radius: Annotated[float, Field(gt=0.0)] = Field(
        1.0,
        description="Radius in meters (for sphere and cylinder)"
    )
    dimensions: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [1.0, 1.0, 1.0],
        description="Side lengths [a, b, c] in meters (for box)"
    )
    side_length: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Equal side length for cube"
    )
    p_start: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, -1.0],
        description="Start point along cylinder axis"
    )
    p_end: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 1.0],
        description="End point along cylinder axis"
    )
    voltage_V: Optional[float] = Field(
        None,
        description="Electrostatic potential of this part [V]"
    )
    capacitance_F: Optional[Annotated[float, Field(ge=0.0)]] = Field(
        None,
        description="Spacecraft capacitance to ground of the readout (amplifier, cables, stray) [F]; used only with "
                    "toggles.enable_floating_spacecraft, where the vacuum capacitance matrix of all conductors is added "
                    "(default 0)"
    )
    resistance_Ohm: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Spacecraft bias resistance to its bias potential voltage_V [Ohm]; used only with "
                    "toggles.enable_floating_spacecraft (default: no leakage)"
    )
    parts: List["AnalyticalSpacecraftPartSchema"] = Field(
        default_factory=list,
        description="Sub-parts for composite spacecraft"
    )

    @field_validator("dimensions")
    @classmethod
    def _validate_dimensions(cls, v: List[float]) -> List[float]:
        if any(d <= 0.0 for d in v):
            raise ValueError(f"Box dimensions must all be positive: {v}")
        return v


class AnalyticalAntennaSchema(StrictBaseModel):
    p_start: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="Antenna base coordinates [x1, y1, z1] in meters"
    )
    p_end: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [1.0, 0.0, 0.0],
        description="Antenna tip coordinates [x2, y2, z2] in meters"
    )
    radius: Annotated[float, Field(gt=0.0)] = Field(
        0.015,
        description="Wire conductor physical radius in meters"
    )
    voltage_V: float = Field(
        0.0,
        description="Antenna bias potential [V]"
    )
    capacitance_F: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="RC circuit input capacitance [F]"
    )
    resistance_Ohm: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="RC circuit input resistance [Ohm]"
    )

    @model_validator(mode="after")
    def _validate_endpoints(self) -> "AnalyticalAntennaSchema":
        if self.p_start == self.p_end:
            raise ValueError(f"Antenna endpoints p_start and p_end cannot be identical: {self.p_start}")
        return self


class AnalyticalGeometrySchema(StrictBaseModel):
    spacecraft: AnalyticalSpacecraftPartSchema = Field(
        default_factory=AnalyticalSpacecraftPartSchema,
        description="Analytical spacecraft geometry definition"
    )
    antennas: List[AnalyticalAntennaSchema] = Field(
        default_factory=list,
        description="List of analytical wire antennas"
    )
    thin_wire_model: bool = Field(
        False,
        description="Sub-grid thin-wire model for antennas thinner than their grid representation: the wire "
                    "nodes carry the line charge of a wire of the true radius (logarithmic near field, effective "
                    "radius of the voxel wire calibrated on the grid), which corrects weighting potentials, "
                    "capacitances and the self-field near the wire. When false the voxelized wire is held at the "
                    "antenna potential and acts as a wire of radius ~ grid spacing"
    )


class GeometrySchema(StrictBaseModel):
    source: Literal["spis", "analytical"] = Field(
        "spis",
        description="Geometry source mode: 'spis' (VTK fields) or 'analytical' (pure shapes)"
    )
    spis: SpisGeometrySchema = Field(
        default_factory=SpisGeometrySchema,
        description="SPIS VTK geometry configuration"
    )
    analytical: AnalyticalGeometrySchema = Field(
        default_factory=AnalyticalGeometrySchema,
        description="Analytical geometry configuration"
    )


class VTKFilesSchema(StrictBaseModel):
    spis_background_potential_file: str = "inputs/spis_V_bg.vtk"
    spacecraft_weighting_file: str = "inputs/spis_Vw_body.vtk"
    antenna_weighting_files: List[str] = Field(
        default_factory=lambda: [
            "inputs/spis_Vw_ant1.vtk",
            "inputs/spis_Vw_ant2.vtk",
            "inputs/spis_Vw_ant3.vtk",
        ]
    )


class TogglesSchema(StrictBaseModel):
    enable_spis_background_field: bool = Field(
        True,
        description="Include static background electric field in particle motion"
    )
    enable_plasma_self_field: bool = Field(
        True,
        description="Solve self-consistent Poisson space-charge potential"
    )
    enable_antenna_particle_collection: bool = Field(
        True,
        description="Collect particles hitting antenna conductors and compute I_col"
    )
    enable_rc_circuit_response: bool = Field(
        True,
        description="Integrate RC circuit differential equations for antenna voltages"
    )
    enable_antenna_bias_voltage: bool = Field(
        True,
        description="Initialize antenna bias voltages at t=0"
    )
    circuit_solver: Literal["rk4", "euler"] = Field(
        "rk4",
        description="Circuit ODE numerical integration method ('rk4' or 'euler')"
    )
    particle_boundary_mode: Literal["open", "periodic"] = Field(
        "open",
        description="Boundary condition for macroparticles at domain borders ('open' or 'periodic')"
    )
    particle_spacecraft_mode: Literal["absorb", "reflect"] = Field(
        "absorb",
        description="Particle interaction mode on spacecraft surface ('absorb' or 'reflect')"
    )
    enable_floating_spacecraft: bool = Field(
        False,
        description="Let the spacecraft body potential float: it is charged by collected and induced (Ramo-Shockley) "
                    "currents and coupled to the antennas through the vacuum capacitance matrix of the conductors plus "
                    "the configured readout capacitances; antenna capacitance_F then means the readout capacitance only. "
                    "When false the spacecraft is held at its fixed potential and each antenna uses capacitance_F as its "
                    "total capacitance"
    )


class ImpactSchema(StrictBaseModel):
    location: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [-2.0, 2.0, 0.0],
        description="Initial coordinates of dust grain before impact [m]"
    )
    direction: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="Flight direction vector of dust grain [vx, vy, vz]"
    )
    time_delay_s: Annotated[float, Field(ge=0.0)] = Field(
        1e-6,
        description="Time delay before cloud expansion begins [s]"
    )
    normal: Optional[Annotated[List[float], Field(min_length=3, max_length=3)]] = Field(
        None,
        description="Target surface normal vector [nx, ny, nz]"
    )
    electron_temperature_eV: Annotated[float, Field(gt=0.0)] = Field(
        2.0,
        description="Electron kinetic temperature of the impact plasma cloud [eV]"
    )
    ion_temperature_eV: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Ion kinetic temperature of the impact plasma cloud [eV] (defaults to electron_temperature_eV if omitted)"
    )
    temperature_eV: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Shorthand kinetic temperature for both electrons and ions in the impact cloud [eV]"
    )
    electron_emission: Literal["half_maxwellian", "isotropic"] = Field(
        "half_maxwellian",
        description="Velocity distribution of the impact-cloud electrons: 'half_maxwellian' (all leave the "
                    "surface) or 'isotropic' (full Maxwellian at the impact point; the half moving into the "
                    "surface is recollected at once, as in the impact-plasma model of Shen et al. 2021, 2023)"
    )
    ion_drift_speed_m_s: Annotated[float, Field(ge=0.0)] = Field(
        0.0,
        description="Ion expansion (drift) speed of the impact cloud [m/s]; ions then form a conical beam around "
                    "the surface normal with ion_temperature_eV as thermal spread in the beam frame. "
                    "0 keeps the thermal half-Maxwellian ions"
    )
    ion_cone_half_angle_deg: Annotated[float, Field(ge=0.0, le=90.0)] = Field(
        90.0,
        description="Half-opening angle of the ion beam around the surface normal [deg]; drift directions are "
                    "uniform in solid angle inside the cone (used only with ion_drift_speed_m_s > 0)"
    )

    @model_validator(mode="before")
    @classmethod
    def _resolve_temperatures_dict(cls, data: Any) -> Any:
        if isinstance(data, dict):
            temp_alias = data.get("temperature_eV")
            if temp_alias is not None:
                data["electron_temperature_eV"] = float(temp_alias)
                data["ion_temperature_eV"] = float(temp_alias)
            elif "electron_temperature_eV" in data and "ion_temperature_eV" not in data:
                data["ion_temperature_eV"] = float(data["electron_temperature_eV"])
        return data

    @model_validator(mode="after")
    def _finalize_temperatures(self) -> "ImpactSchema":
        if self.temperature_eV is not None:
            object.__setattr__(self, "electron_temperature_eV", float(self.temperature_eV))
            object.__setattr__(self, "ion_temperature_eV", float(self.temperature_eV))
        elif self.ion_temperature_eV is None:
            object.__setattr__(self, "ion_temperature_eV", float(self.electron_temperature_eV))
        return self


class PhysicsSchema(StrictBaseModel):
    ion_mass_amu: Annotated[float, Field(gt=0.0)] = Field(
        27.0,
        description="Ion mass in atomic mass units (e.g. 27.0 for Al)"
    )
    impact_cloud_temperature_eV: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Legacy alias: Initial kinetic temperature of impact cloud [eV] (superseded by impact.electron_temperature_eV and impact.ion_temperature_eV)"
    )
    solar_wind_electron_temp_eV: Annotated[float, Field(gt=0.0)] = Field(
        15.0,
        description="Ambient solar wind electron temperature [eV]"
    )
    solar_wind_ion_temp_eV: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Ambient solar wind ion temperature [eV] (defaults to solar_wind_electron_temp_eV if omitted)"
    )
    solar_wind_density_m3: Annotated[float, Field(gt=0.0)] = Field(
        1e7,
        description="Ambient solar wind plasma density [m^-3]"
    )
    total_impact_charge_C: Annotated[float, Field(gt=0.0)] = Field(
        50e-12,
        description="Total charge released by dust impact [C]"
    )
    plasma_injection_mode: Literal["point_cloud", "homogeneous"] = Field(
        "point_cloud",
        description="Injection pattern: 'point_cloud' (impact spot) or 'homogeneous' (solar wind domain)"
    )
    impact: ImpactSchema = Field(
        default_factory=ImpactSchema,
        description="Dust grain impact trajectory, timing, and cloud temperatures"
    )
    spacecraft_voltage_V: Optional[float] = Field(
        None,
        description="Spacecraft body potential override [V]"
    )
    antenna_capacitance_F: Optional[List[Annotated[float, Field(gt=0.0)]]] = Field(
        None,
        description="Capacitances per antenna [F]"
    )
    antenna_resistance_Ohm: Optional[List[Annotated[float, Field(gt=0.0)]]] = Field(
        None,
        description="Sheath resistances per antenna [Ohm]"
    )
    antenna_bias_voltage_V: Optional[List[float]] = Field(
        None,
        description="Bias potentials per antenna [V]"
    )

    @model_validator(mode="before")
    @classmethod
    def _resolve_legacy_physics(cls, data: Any) -> Any:
        if isinstance(data, dict):
            legacy_temp = data.get("impact_cloud_temperature_eV")
            impact_data = data.get("impact")
            if legacy_temp is not None:
                if impact_data is None:
                    data["impact"] = {
                        "electron_temperature_eV": float(legacy_temp),
                        "ion_temperature_eV": float(legacy_temp),
                    }
                elif isinstance(impact_data, dict):
                    if "electron_temperature_eV" not in impact_data and "temperature_eV" not in impact_data:
                        impact_data["electron_temperature_eV"] = float(legacy_temp)
                    if "ion_temperature_eV" not in impact_data and "temperature_eV" not in impact_data:
                        impact_data["ion_temperature_eV"] = float(legacy_temp)
            sw_e = data.get("solar_wind_electron_temp_eV")
            sw_i = data.get("solar_wind_ion_temp_eV")
            if sw_e is not None and sw_i is None:
                data["solar_wind_ion_temp_eV"] = float(sw_e)
        return data

    @model_validator(mode="after")
    def _finalize_physics_temperatures(self) -> "PhysicsSchema":
        if self.solar_wind_ion_temp_eV is None:
            object.__setattr__(self, "solar_wind_ion_temp_eV", float(self.solar_wind_electron_temp_eV))
        if self.impact_cloud_temperature_eV is None:
            object.__setattr__(self, "impact_cloud_temperature_eV", float(self.impact.electron_temperature_eV))
        return self


class NumericSchema(StrictBaseModel):
    num_macroparticles: Annotated[int, Field(gt=0)] = Field(
        20000,
        description="Total number of macroparticles in PIC simulation"
    )
    time_step_s: Annotated[float, Field(gt=0.0)] = Field(
        2e-9,
        description="Discrete simulation time step Delta t [s]"
    )
    num_time_steps: Optional[Annotated[int, Field(gt=0)]] = Field(
        10000,
        description="Total number of simulation steps"
    )
    simulation_duration_s: Optional[Annotated[float, Field(gt=0.0)]] = Field(
        None,
        description="Physical simulation duration in seconds (T = N_steps * dt)"
    )
    domain_half_length_m: Annotated[List[float], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [5.0, 5.0, 5.0],
        description="Domain half-lengths [Lx, Ly, Lz] in meters (or single float for isotropic)"
    )
    grid_nodes: Annotated[List[int], Field(min_length=3, max_length=3)] = Field(
        default_factory=lambda: [35, 35, 35],
        description="Rectilinear grid resolution [Nx, Ny, Nz] (or single integer)"
    )
    field_precision: Literal["float32", "float64"] = Field(
        "float32",
        description="Floating-point precision for 3D static background and weighting grids ('float32' saves 50% RAM)"
    )
    random_seed: Optional[Annotated[int, Field(ge=0)]] = Field(
        None,
        description="Seed of the random generator used to load the particles; equal seeds give identical runs, "
                    "different seeds independent realisations (statistical error). None = unseeded"
    )

    @field_validator("domain_half_length_m", mode="before")
    @classmethod
    def _normalize_domain_half_length(cls, v: Any) -> Any:
        if isinstance(v, (int, float)):
            val = float(v)
            return [val, val, val]
        return v

    @field_validator("grid_nodes", mode="before")
    @classmethod
    def _normalize_grid_nodes(cls, v: Any) -> Any:
        if isinstance(v, (int, float)):
            val = int(v)
            return [val, val, val]
        return v

    @field_validator("domain_half_length_m")
    @classmethod
    def _validate_domain_half_length(cls, v: List[float]) -> List[float]:
        if any(l <= 0.0 for l in v):
            raise ValueError(f"Domain half-lengths must all be positive: {v}")
        return v

    @field_validator("grid_nodes")
    @classmethod
    def _validate_grid_nodes(cls, v: List[int]) -> List[int]:
        if any(n < 2 for n in v):
            raise ValueError(f"Grid nodes in each dimension must be at least 2: {v}")
        return v

    @model_validator(mode="after")
    def _resolve_steps_and_duration(self) -> "NumericSchema":
        if self.num_time_steps is None and self.simulation_duration_s is not None:
            self.num_time_steps = int(round(self.simulation_duration_s / self.time_step_s))
        elif self.num_time_steps is None:
            self.num_time_steps = 10000
        return self


class PlottingSchema(StrictBaseModel):
    run_physical_simulation: bool = Field(True, description="Run PIC simulation solver")
    show_interactive_gui_windows: bool = Field(False, description="Open interactive Matplotlib windows")
    save_plots_to_disk: bool = Field(True, description="Save static PNG/GIF plots to disk")
    export_csv_time_series: bool = Field(False, description="Export antenna currents/voltages to CSV")

    show_currents: bool = Field(True, description="Plot antenna currents and voltages")
    show_monopole_dipole: bool = Field(
        True,
        description="Plot monopole (V_antenna - V_spacecraft) and dipole (V_i - V_j) signals"
    )
    dipole_pairs: List[Annotated[List[Annotated[int, Field(ge=1)]], Field(min_length=2, max_length=2)]] = Field(
        default_factory=list,
        description="Antenna pairs [i, j] (1-based) plotted as dipoles V_i - V_j; empty = consecutive pairs "
                    "[1, 2], [3, 4], ..."
    )
    show_fields_slice: bool = Field(True, description="Generate potential slice animation")
    show_potential_line_x: bool = Field(True, description="Plot electric potential along X-axis at t=0, T/2, 3T/4, T")
    show_particles_3d: bool = Field(True, description="Generate 3D particle animation")
    show_velocity_anim: bool = Field(True, description="Generate velocity phase space animation")

    output_format: Literal["h5", "npz"] = Field("h5", description="Primary data storage format ('h5' or 'npz')")
    output_h5_filepath: str = "outputs/out_3d_vysledky.h5"
    output_npz_filepath: str = "outputs/out_3d_vysledky.npz"
    output_csv_filepath: str = "outputs/out_3d_vysledky_simulace.csv"

    enable_checkpointing: bool = Field(True, description="Enable periodic simulation state checkpoints")
    checkpoint_interval_steps: Annotated[int, Field(gt=0)] = 500

    export_vtk: bool = Field(False, description="Export time series to ParaView VTK/PVD files")
    vtk_output_dir: str = "outputs/paraview_vtk"

    file_currents: str = "outputs/out_3d_proudy_napeti.png"
    file_monopole_dipole: str = "outputs/out_3d_monopol_dipol.png"
    file_fields_anim: str = "outputs/out_3d_animace_pole_potencial.gif"
    file_potential_line_x: str = "outputs/out_3d_potencial_osa_x.png"
    file_particles_anim: str = "outputs/out_3d_animace_pozice_castic.gif"
    file_velocity_anim: str = "outputs/out_3d_animace_rychlosti.gif"


class SimulationConfigSchema(StrictBaseModel):
    """
    Root configuration schema representing the complete config.json file.
    Validates all sections with fail-fast strictness and type checking.
    """
    schema_: Optional[str] = Field(default=None, alias="$schema", description="URI to JSON Schema")
    geometry: GeometrySchema = Field(default_factory=GeometrySchema, description="Geometry setup")
    toggles: TogglesSchema = Field(default_factory=TogglesSchema, description="Physics feature flags")
    physics: PhysicsSchema = Field(default_factory=PhysicsSchema, description="Plasma and impact parameters")
    numeric: NumericSchema = Field(default_factory=NumericSchema, description="Discretization and time stepping")
    plotting: PlottingSchema = Field(default_factory=PlottingSchema, description="Outputs and visualization")
    vtk_files: Optional[VTKFilesSchema] = None

    @model_validator(mode="after")
    def _sync_legacy_vtk(self) -> "SimulationConfigSchema":
        if self.vtk_files is not None:
            self.geometry.spis.background_potential_file = self.vtk_files.spis_background_potential_file
            self.geometry.spis.spacecraft.weighting_file = self.vtk_files.spacecraft_weighting_file
            self.geometry.spis.spacecraft_weighting_file = self.vtk_files.spacecraft_weighting_file
            self.geometry.spis.antenna_weighting_files = list(self.vtk_files.antenna_weighting_files)
            self.geometry.spis.antennas = [
                SpisAntennaSchema(weighting_file=f)
                for f in self.vtk_files.antenna_weighting_files
            ]
        return self


def format_validation_error(err: ValidationError) -> str:
    """Format Pydantic ValidationError into an ASCII-safe, readable diagnostic message."""
    lines = ["[CHYBA KONFIGURACE] Neplatne nastaveni v konfiguracnim souboru:"]
    for error in err.errors():
        loc = " -> ".join(str(p) for p in error.get("loc", []))
        msg = error.get("msg", "")
        inp = error.get("input", None)
        inp_str = f" (predana hodnota: {inp!r})" if inp is not None else ""
        lines.append(f"  * Pole [{loc}]: {msg}{inp_str}")
    return "\n".join(lines)
