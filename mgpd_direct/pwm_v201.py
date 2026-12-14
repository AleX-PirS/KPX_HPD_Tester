"""Ideal-timer calculation for the optional v2.01 CTRL burst investigation."""

TIMER_TICK_NS = 10
FIXED_SETUP_TICKS = 1000
FIXED_RECOVERY_TICKS = 1000
PERIOD_TICKS = 1000  # F=100 at an assumed 100 MHz timer clock
HIGH_TICKS = 500     # W=5000


def ctrl_gate_ticks(duration_ns):
    return duration_ns // TIMER_TICK_NS if duration_ns >= 1000 else 100


def ideal_burst_report(periods):
    """Derive a timed-shutter argument from a target N. Firmware has no N argument."""
    if type(periods) is not int or not 1 <= periods <= 100_000:
        raise ValueError('diagnostic target period count must be in 1..100000')
    duration_ns = periods * PERIOD_TICKS * TIMER_TICK_NS
    gate_ticks = ctrl_gate_ticks(duration_ns)
    return dict(origin='STATIC_IDEAL_TIMER_CALCULATION', server_version='2.01',
                target_periods=periods, server_accepts_explicit_period_count=False,
                timed_shutter_arg_ns=duration_ns, assumed_timer_tick_ns=TIMER_TICK_NS,
                pwm_frequency_khz=100, pwm_high_ns=HIGH_TICKS * TIMER_TICK_NS,
                fixed_setup_ns=FIXED_SETUP_TICKS * TIMER_TICK_NS,
                fixed_recovery_ns=FIXED_RECOVERY_TICKS * TIMER_TICK_NS,
                ideal_shutter_ns=(gate_ticks + FIXED_SETUP_TICKS + FIXED_RECOVERY_TICKS) * TIMER_TICK_NS,
                ideal_estimated_periods=gate_ticks // PERIOD_TICKS,
                server_reported_estimate=None, hardware_confirmed_periods=None)
