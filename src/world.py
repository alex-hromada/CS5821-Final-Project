"""Rule simulator for the Aquarium World (rules card v1).

Used only to check the numbers behind each item's 1.0 option.
"""

WU_PER_FISH = 0.5
PPM_PER_WU = 0.1
SUBSTRATE_WU_PER_CM = 2.0
PLANT_WU_PER_DARK_HOUR = 0.05
PLANT_O2_PER_LIGHT_HOUR = 0.5
PLANT_O2_USE_PER_DARK_HOUR = 0.05
FISH_O2_USE_PER_HOUR = 0.02
O2_CAP = 10.0

REF = dict(depth_cm=5, fish=18, bunches=4, light_h=14, dark_h=10, gh=6)


def substrate_capacity(depth_cm=5, vacuumed_fraction=0.0):
    """R1: WU/day processed by the substrate."""
    return SUBSTRATE_WU_PER_CM * depth_cm * (1 - vacuumed_fraction)


def plant_uptake(bunches=4, dark_h=10):
    """R3: maximum WU absorbed per night."""
    return bunches * PLANT_WU_PER_DARK_HOUR * dark_h


def ammonia_rise_per_day(load_wu, capacity_wu, plant_wu):
    """R1 + R3: ppm of ammonia added per day (0 if fully processed)."""
    return max(0.0, load_wu - capacity_wu - plant_wu) * PPM_PER_WU


def ammonia_after_days(days, rise_per_day, start=0.0):
    return start + rise_per_day * days


def night_o2_use(o2_fish=18, bunches=4):
    """R2: mg/L used per dark hour (fish that breathe air are not counted)."""
    return o2_fish * FISH_O2_USE_PER_HOUR + bunches * PLANT_O2_USE_PER_DARK_HOUR


def day_o2_net(o2_fish=18, bunches=4):
    """R2: net mg/L gained per light hour."""
    return bunches * PLANT_O2_PER_LIGHT_HOUR - o2_fish * FISH_O2_USE_PER_HOUR


def o2_after_dark(hours, o2_fish=18, bunches=4, start=O2_CAP):
    return start - night_o2_use(o2_fish, bunches) * hours


def hours_until_o2(level, o2_fish=18, bunches=4, start=O2_CAP):
    """Dark hours until oxygen falls to `level`."""
    return (start - level) / night_o2_use(o2_fish, bunches)


def hours_to_refill(start, o2_fish=18, bunches=4):
    """Light hours to climb from `start` back to the 10 mg/L cap."""
    return (O2_CAP - start) / day_o2_net(o2_fish, bunches)


def gh_multiplier(gh):
    """R4: toxicity multiplier from hardness."""
    if gh < 4:
        return 2.0
    if gh > 10:
        return 0.5
    return 1.0


def effective(measured, gh):
    return measured * gh_multiplier(gh)


def mix_gh(tank_gh, tap_gh, change_fraction):
    return tank_gh * (1 - change_fraction) + tap_gh * change_fraction


def ammonia_band(eff_ppm):
    if eff_ppm > 2.0:
        return "lethal"
    if eff_ppm > 0.5:
        return "stress"
    return "ok"


def o2_band(mg_l):
    if mg_l < 2:
        return "lethal"
    if mg_l < 4:
        return "stress"
    return "ok"
