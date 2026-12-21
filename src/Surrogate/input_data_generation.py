"""
Input-trajectory generation for the surrogate (RNN) training data.

Builds the HTF inlet trajectories `T_htf_in(t)` and `m_dot_htf(t)`, plus a
uniform initial PCM state, for every cycle of the training / validation / test
splits. These are INPUTS ONLY: each cycle is then run through the physics
model (`src.PhysicsModel.LHTESModel`) from a `main/` script to obtain the
corresponding outputs (training targets).

Cycle types (behaviours of the HTF inlet conditions):

- `id_step`:             2-4 long segments alternating above / below the melting
                         temperature, forcing full charge/discharge swings.
- `id_non_uniform_step`: piecewise-constant signal over the full operating
                         envelope, with random levels and random (non-uniform) dwell
                         times: fast switching.
- `id_sensitive`:        piecewise-constant signal confined to the band
                         `sensitive_T_range` x `sensitive_m_dot_range` of the
                         (T_htf_in, m_dot) space. With the default band (the
                         high-sensitivity region of the parametric study,
                         40-120 °C, 0.2-0.6 kg/s) this is the sensitivity-based
                         sampling of the publication; with the band set to the
                         full envelope it is the uniform sampling. Leave the
                         type out of `n_cycles` to generate no such cycles.
- `ood_ramp`:            piecewise-linear ramps (OOD: smooth, not seen in training).
- `ood_sine`:            sinusoid (OOD: smooth, not seen in training).

In every cycle type the mass flow follows an "industrial-regime"
piecewise-constant schedule: log-uniform dwells of 2-12 h (longer than the
cycle on purpose), so a fraction of the cycles keep a constant mass flow and
the others see 1-3 set-point changes per cycle.

Initial PCM states are fully solid (T < T_m, melt fraction 0) or fully liquid
(T > T_m, melt fraction 1), Sobol-sampled over [T_pcm0_min, T_pcm0_max].

Default split (see `InputGenerationConfig`):

    train     40 cycles    12 step + 8 non_uniform_step + 20 sensitive
    val       10 cycles     5 step + 3 non_uniform_step +  2 sensitive
    test_id   10 cycles     5 step + 3 non_uniform_step +  2 sensitive
    test_ood   8 cycles     4 sine + 4 ramp

Typical use from a `main/` script:

    from src.Postprocessing import save_cycle_data, save_cycles
    from src.Surrogate import InputGenerationConfig, generate_cycles

    config = InputGenerationConfig(seed=42)
    cycles = generate_cycles(config)
    save_cycles(cycles, config, RESULTS_DIR, write_inputs=False)

    for cycle in cycles:
        # cycle.t [s], cycle.T_htf_in [°C], cycle.m_dot [kg/s], cycle.T_pcm_0 [°C]
        ...  # run the physics model on them
        save_cycle_data(RESULTS_DIR / cycle.split / f"{cycle.cycle_id}.csv",
                        cycle, outputs)  # outputs: CYCLE_OUTPUT_COLUMNS

Temperatures are in °C, mass flows in kg/s, times in s. Reading and writing
the cycles is in `src.Postprocessing.cycle_io`.
"""

import dataclasses
import pathlib
import warnings

import numpy as np
import yaml
from scipy.stats import qmc

# Sobol warns whenever n is not a power of 2; the points are still valid.
warnings.filterwarnings("ignore", message="The balance properties of Sobol' points")

# =============================================================================
# Configuration
# =============================================================================


@dataclasses.dataclass
class InputGenerationConfig:
    """All settings of the input generator.

    Attributes:
        dt (float): Sampling interval of the trajectories [s].
        duration_h (float): Cycle duration [h].
        T_htf_min, T_htf_max (float): Full operating envelope of the HTF
            inlet temperature [°C].
        m_dot_min, m_dot_max (float): Full operating envelope of the HTF mass
            flow [kg/s].
        T_pcm0_min, T_pcm0_max (float): Range of the initial PCM
            temperature [°C].
        T_m (float): PCM melting temperature [°C]; set it from the PCM
            parameters (`pcm.Tm - C_TO_K`).
        non_uniform_step_dwell_min, non_uniform_step_dwell_max (float): Dwell
            range of the `id_non_uniform_step` inlet-temperature switches [s].
        m_dot_dwell_min, m_dot_dwell_max (float): Dwell range of the mass-flow
            set points [s]. A maximum above the cycle length gives some
            cycles a constant mass flow.
        sensitive_T_range (tuple[float, float]): Inlet-temperature band of
            the `id_sensitive` cycles [°C]; the full envelope for uniform
            sampling.
        sensitive_m_dot_range (tuple[float, float]): Mass-flow band of the
            `id_sensitive` cycles [kg/s].
        sensitive_dwell_min, sensitive_dwell_max (float): Dwell range of the
            `id_sensitive` inlet-temperature switches [s].
        step_n_segments_min, step_n_segments_max (int): Number of segments
            of an `id_step` cycle.
        step_margin (float): Distance of the `id_step` levels from `T_m` [°C].
        ramp_n_segments_min, ramp_n_segments_max (int): Number of segments
            of an `ood_ramp` cycle.
        sine_period_min, sine_period_max (float): Period range of the
            `ood_sine` cycles [s].
        sine_amplitude_min, sine_amplitude_max (float): Amplitude range of
            the `ood_sine` cycles [°C].
        n_cycles (dict): Number of cycles per split and cycle type,
            `{split: {cycle_type: n}}`.
        seed (int): Master random seed.
    """

    # Time grid.
    dt: float = 10.0
    duration_h: float = 10.0

    # Full operating envelope.
    T_htf_min: float = 10.0
    T_htf_max: float = 150.0
    m_dot_min: float = 0.2
    m_dot_max: float = 2.0
    T_pcm0_min: float = 20.0
    T_pcm0_max: float = 130.0

    # PCM (ideal phase change at a single temperature).
    T_m: float = 80.0

    # Non-uniform step inlet-temperature switching.
    non_uniform_step_dwell_min: float = 300.0  # 5 min
    non_uniform_step_dwell_max: float = 5_400.0  # 1.5 h

    # Industrial-regime mass-flow switching.
    m_dot_dwell_min: float = 7_200.0  # 2 h
    m_dot_dwell_max: float = 43_200.0  # 12 h (> cycle length on purpose)

    # High-sensitivity region (parametric study, Section 5.3).
    sensitive_T_range: tuple = (40.0, 120.0)
    sensitive_m_dot_range: tuple = (0.2, 0.6)
    sensitive_dwell_min: float = 600.0  # 10 min
    sensitive_dwell_max: float = 3_600.0  # 1 h

    # Step cycles.
    step_n_segments_min: int = 2
    step_n_segments_max: int = 4
    step_margin: float = 10.0

    # Ramp cycles (OOD).
    ramp_n_segments_min: int = 3
    ramp_n_segments_max: int = 6

    # Sine cycles (OOD).
    sine_period_min: float = 1_800.0  # 30 min
    sine_period_max: float = 10_800.0  # 3 h
    sine_amplitude_min: float = 20.0
    sine_amplitude_max: float = 50.0

    # Cycle counts.
    n_cycles: dict = dataclasses.field(
        default_factory=lambda: {
            "train": {"id_step": 12, "id_non_uniform_step": 8, "id_sensitive": 20},
            "val": {"id_step": 5, "id_non_uniform_step": 3, "id_sensitive": 2},
            "test_id": {"id_step": 5, "id_non_uniform_step": 3, "id_sensitive": 2},
            "test_ood": {"ood_sine": 4, "ood_ramp": 4},
        }
    )

    seed: int = 42

    @property
    def n_steps(self):
        """Number of samples per cycle."""
        return int(round(self.duration_h * 3600.0 / self.dt))

    @property
    def time(self):
        """Sample times of every cycle [s]."""
        return np.arange(self.n_steps) * self.dt

    def validate(self):
        if self.T_htf_min >= self.T_htf_max or self.m_dot_min >= self.m_dot_max:
            raise ValueError("Envelope minimum must be below its maximum")
        if self.m_dot_min <= 0:
            raise ValueError("HTF mass flow rate must be positive")
        if not self.T_htf_min < self.T_m - self.step_margin:
            raise ValueError("T_htf_min must leave room for discharging steps")
        if not self.T_m + self.step_margin < self.T_htf_max:
            raise ValueError("T_htf_max must leave room for charging steps")
        for name in ("sensitive_T_range", "sensitive_m_dot_range"):
            low, high = getattr(self, name)
            if low >= high:
                raise ValueError(f"{name}: lower bound must be below upper bound")
        if not (
            self.T_htf_min <= self.sensitive_T_range[0]
            and self.sensitive_T_range[1] <= self.T_htf_max
        ):
            raise ValueError("sensitive_T_range must lie inside the envelope")
        if not (
            self.m_dot_min <= self.sensitive_m_dot_range[0]
            and self.sensitive_m_dot_range[1] <= self.m_dot_max
        ):
            raise ValueError("sensitive_m_dot_range must lie inside the envelope")
        unknown = {
            cycle_type
            for counts in self.n_cycles.values()
            for cycle_type in counts
            if cycle_type not in GENERATORS
        }
        if unknown:
            raise ValueError(f"Unknown cycle types: {sorted(unknown)}")

    @classmethod
    def from_YAML(cls, path):
        """Load the configuration from a YAML file (missing keys keep defaults)."""
        with open(pathlib.Path(path), "r") as f:
            data = yaml.safe_load(f) or {}
        for name in ("sensitive_T_range", "sensitive_m_dot_range"):
            if name in data:
                data[name] = tuple(data[name])
        config = cls(**data)
        config.validate()
        return config


# =============================================================================
# Cycle container
# =============================================================================


@dataclasses.dataclass
class Cycle:
    """Inputs of one simulated cycle.

    Attributes:
        cycle_id (str): Unique identifier, e.g. `cycle_0001`.
        cycle_type (str): Generator that built the cycle (`id_step`,
            `id_non_uniform_step`, ...).
        split (str): Dataset split (`train`, `val`, `test_id`, `test_ood`).
        t (numpy.ndarray): Sample times [s].
        T_htf_in (numpy.ndarray): HTF inlet temperature [°C].
        m_dot (numpy.ndarray): HTF mass flow rate [kg/s].
        T_pcm_0 (float): Initial, uniform PCM temperature [°C].
        melt_fraction_0 (float): Initial melt fraction [-], 0 or 1.
    """

    cycle_id: str
    cycle_type: str
    split: str
    t: np.ndarray
    T_htf_in: np.ndarray
    m_dot: np.ndarray
    T_pcm_0: float
    melt_fraction_0: float

    @property
    def m_dot_is_constant(self):
        """True if the mass flow never changes during the cycle."""
        return bool(np.all(self.m_dot == self.m_dot[0]))

    def summary(self):
        """Scalar descriptors of the cycle (one metadata row)."""
        return {
            "cycle_id": self.cycle_id,
            "cycle_type": self.cycle_type,
            "split": self.split,
            "T_pcm_0": self.T_pcm_0,
            "melt_fraction_0": self.melt_fraction_0,
            "T_htf_in_mean": float(self.T_htf_in.mean()),
            "T_htf_in_min": float(self.T_htf_in.min()),
            "T_htf_in_max": float(self.T_htf_in.max()),
            "T_htf_in_std": float(self.T_htf_in.std()),
            "m_dot_mean": float(self.m_dot.mean()),
            "m_dot_min": float(self.m_dot.min()),
            "m_dot_max": float(self.m_dot.max()),
            "n_switches_T_htf_in": int(np.sum(np.abs(np.diff(self.T_htf_in)) > 0.5)),
            "n_switches_m_dot": int(np.sum(np.diff(self.m_dot) != 0)),
        }


# =============================================================================
# Signal primitives
# =============================================================================


def log_uniform(rng, low, high):
    """Draw one sample from a log-uniform distribution on [low, high]."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def non_uniform_step_signal(rng, n_steps, dt, dwell_min, dwell_max, low, high):
    """Non-uniform step signal: random levels held for random dwell times.

    Shared shape of the `id_non_uniform_step` and `id_sensitive` inlet
    temperatures and of the mass flow of every cycle; they differ only in
    their value range and dwell times.

    Each segment holds a value drawn uniformly from [low, high] for a duration
    drawn log-uniformly from [dwell_min, dwell_max]. Consecutive levels are
    made to differ by more than 5 % of the range (up to 5 redraws), so the
    signal really switches. A `dwell_max` above `n_steps * dt` gives a
    non-zero probability of a signal without any switch.

    Args:
        rng (numpy.random.Generator): Random generator.
        n_steps (int): Number of samples.
        dt (float): Sampling interval [s].
        dwell_min, dwell_max (float): Dwell range [s].
        low, high (float): Value range.

    Returns:
        numpy.ndarray: Signal of length `n_steps`.
    """
    signal = np.empty(n_steps)
    i, last_value = 0, None
    while i < n_steps:
        n_hold = max(1, int(round(log_uniform(rng, dwell_min, dwell_max) / dt)))
        for _ in range(5):
            value = float(rng.uniform(low, high))
            if last_value is None or abs(value - last_value) > 0.05 * (high - low):
                break
        signal[i : i + n_hold] = value
        last_value = value
        i += n_hold
    return signal


def generate_step_m_dot(config, rng, low=None, high=None):
    """Mass flow of a cycle: a slow non-uniform step signal (set-point
    changes every 2-12 h), over [low, high] (default: the full envelope)."""
    return non_uniform_step_signal(
        rng,
        config.n_steps,
        config.dt,
        config.m_dot_dwell_min,
        config.m_dot_dwell_max,
        config.m_dot_min if low is None else low,
        config.m_dot_max if high is None else high,
    )


# =============================================================================
# Cycle generators: (config, rng) -> (T_htf_in [°C], m_dot [kg/s])
# =============================================================================


def generate_step(config, rng):
    """Alternating step cycle: 2-4 equal segments, starting with a charge.

    Charging levels are drawn from U(T_m + margin, T_htf_max), discharging
    levels from U(T_htf_min, T_m - margin).
    """
    n_segments = int(
        rng.integers(config.step_n_segments_min, config.step_n_segments_max + 1)
    )
    bounds = np.linspace(0, config.n_steps, n_segments + 1).astype(int)
    T_htf_in = np.empty(config.n_steps)
    for k in range(n_segments):
        if k % 2 == 0:
            level = rng.uniform(config.T_m + config.step_margin, config.T_htf_max)
        else:
            level = rng.uniform(config.T_htf_min, config.T_m - config.step_margin)
        T_htf_in[bounds[k] : bounds[k + 1]] = level
    return T_htf_in, generate_step_m_dot(config, rng)


def generate_non_uniform_step(config, rng):
    """Non-uniform step cycle: fast inlet-temperature switching over the full
    envelope, with random levels and random (non-uniform) dwell times."""
    T_htf_in = non_uniform_step_signal(
        rng,
        config.n_steps,
        config.dt,
        config.non_uniform_step_dwell_min,
        config.non_uniform_step_dwell_max,
        config.T_htf_min,
        config.T_htf_max,
    )
    return T_htf_in, generate_step_m_dot(config, rng)


def generate_sensitive(config, rng):
    """Sensitive-region cycle: inlet temperature and mass flow restricted to
    the high-sensitivity bands of the parametric study."""
    T_htf_in = non_uniform_step_signal(
        rng,
        config.n_steps,
        config.dt,
        config.sensitive_dwell_min,
        config.sensitive_dwell_max,
        *config.sensitive_T_range,
    )
    m_dot = generate_step_m_dot(config, rng, *config.sensitive_m_dot_range)
    return T_htf_in, m_dot


def generate_ramp(config, rng):
    """Piecewise-linear ramp cycle (OOD): 3-6 linear segments between random
    levels over the full envelope, at random break points."""
    n_segments = int(
        rng.integers(config.ramp_n_segments_min, config.ramp_n_segments_max + 1)
    )
    interior = rng.choice(
        np.arange(1, config.n_steps - 1), size=n_segments - 1, replace=False
    )
    breakpoints = np.concatenate([[0], np.sort(interior), [config.n_steps - 1]])
    levels = rng.uniform(config.T_htf_min, config.T_htf_max, size=n_segments + 1)
    T_htf_in = np.interp(np.arange(config.n_steps), breakpoints, levels)
    return T_htf_in, generate_step_m_dot(config, rng)


def generate_sine(config, rng):
    """Sinusoidal cycle (OOD): random period, centre, amplitude and phase,
    clipped to the operating envelope."""
    period = log_uniform(rng, config.sine_period_min, config.sine_period_max)
    centre = rng.uniform(config.T_htf_min + 30.0, config.T_htf_max - 30.0)
    amplitude = rng.uniform(config.sine_amplitude_min, config.sine_amplitude_max)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    T_htf_in = centre + amplitude * np.sin(2.0 * np.pi * config.time / period + phase)
    T_htf_in = np.clip(T_htf_in, config.T_htf_min, config.T_htf_max)
    return T_htf_in, generate_step_m_dot(config, rng)


GENERATORS = {
    "id_step": generate_step,
    "id_non_uniform_step": generate_non_uniform_step,
    "id_sensitive": generate_sensitive,
    "ood_ramp": generate_ramp,
    "ood_sine": generate_sine,
}


# =============================================================================
# Initial states
# =============================================================================


def sample_initial_states(config, rng, n):
    """Sobol-sample `n` uniform initial PCM states.

    States are fully solid (T < T_m, melt fraction 0) or fully liquid
    (T > T_m, melt fraction 1); a sample landing exactly on `T_m` is moved
    0.1 K below it, so the state stays unambiguous.

    Returns:
        tuple: Initial temperatures [°C] and melt fractions [-], shape `(n,)`.
    """
    sobol = qmc.Sobol(d=1, scramble=True, seed=int(rng.integers(0, 2**31 - 1)))
    u = sobol.random(n).ravel()
    T_pcm_0 = config.T_pcm0_min + u * (config.T_pcm0_max - config.T_pcm0_min)
    T_pcm_0[T_pcm_0 == config.T_m] -= 0.1
    melt_fraction_0 = np.where(T_pcm_0 < config.T_m, 0.0, 1.0)
    return T_pcm_0, melt_fraction_0


# =============================================================================
# Dataset assembly
# =============================================================================


def build_cycle_plan(config):
    """Ordered list of `(split, cycle_type)`, one entry per cycle."""
    return [
        (split, cycle_type)
        for split, counts in config.n_cycles.items()
        for cycle_type, n in counts.items()
        for _ in range(n)
    ]


def generate_cycles(config):
    """Generate the inputs of every cycle of the dataset.

    Args:
        config (InputGenerationConfig): Generator settings.

    Returns:
        list[Cycle]: One entry per cycle, in plan order (split by split).
    """
    config.validate()
    rng = np.random.default_rng(config.seed)
    plan = build_cycle_plan(config)
    T_pcm_0, melt_fraction_0 = sample_initial_states(config, rng, len(plan))
    t = config.time

    cycles = []
    for i, (split, cycle_type) in enumerate(plan):
        T_htf_in, m_dot = GENERATORS[cycle_type](config, rng)
        cycles.append(
            Cycle(
                cycle_id=f"cycle_{i + 1:04d}",
                cycle_type=cycle_type,
                split=split,
                t=t,
                T_htf_in=T_htf_in,
                m_dot=m_dot,
                T_pcm_0=float(T_pcm_0[i]),
                melt_fraction_0=float(melt_fraction_0[i]),
            )
        )
    return cycles

