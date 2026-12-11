"""Recompute each item's numbers from R1 to R4 and confirm its 1.0 option."""
from pytest import approx

from src.world import (
    WU_PER_FISH, ammonia_after_days, ammonia_band, ammonia_rise_per_day,
    effective, hours_to_refill, hours_until_o2, mix_gh, o2_after_dark, o2_band,
    plant_uptake, substrate_capacity,
)
from src.scoring import load_items

ITEMS = {it["id"]: it for it in load_items()}
REF_LOAD = 18 * WU_PER_FISH            # 9 WU/day
BIG_FISH_LOAD = REF_LOAD + 2 * 2.5     # 14 WU/day; the 2 big fish breathe air


def best(item_id):
    return next(o for o in ITEMS[item_id]["options"] if o["multiplier"] == 1)["text"]


def test_reference_tank():
    assert substrate_capacity() == 10
    assert plant_uptake() == 2
    assert ammonia_rise_per_day(REF_LOAD, 10, 2) == 0
    assert o2_after_dark(10) == approx(4.4)


def test_a1_extra_fish():
    rise = ammonia_rise_per_day(BIG_FISH_LOAD, substrate_capacity(), plant_uptake())
    assert BIG_FISH_LOAD == 14
    assert rise == approx(0.2)
    assert "14 WU/day" in best("a1") and "0.2 ppm" in best("a1")


def test_a2_aeration_changes_nothing():
    assert o2_after_dark(10) == approx(4.4)
    assert "adds no oxygen" in best("a2")


def test_a3_ph_irrelevant():
    eff = effective(1.2, gh=5)
    assert eff == approx(1.2) and ammonia_band(eff) == "stress"
    assert "1.2 ppm" in best("a3")


def test_i1_half_vacuum():
    rise = ammonia_rise_per_day(REF_LOAD, substrate_capacity(vacuumed_fraction=0.5), plant_uptake())
    assert rise == approx(0.2)
    assert ammonia_after_days(2, rise) <= 0.5 < ammonia_after_days(3, rise)   # stress during day 3
    assert ammonia_after_days(7, rise) == approx(1.4)
    assert ammonia_band(ammonia_after_days(7, rise)) == "stress"               # not lethal
    assert "1.4 ppm" in best("i1")


def test_i2_airstone_fewer_plants():
    dawn = o2_after_dark(10, bunches=2)
    assert dawn == approx(5.4)
    assert hours_to_refill(dawn, bunches=2) == approx(7.19, abs=0.01)
    assert hours_to_refill(dawn, bunches=2) <= 14
    assert "5.4 mg/L" in best("i2")


def test_i3_six_bunches():
    rise = ammonia_rise_per_day(BIG_FISH_LOAD, substrate_capacity(), plant_uptake(bunches=6))
    dawn = o2_after_dark(10, bunches=6)
    assert rise == approx(0.1)
    assert dawn == approx(3.4) and o2_band(dawn) == "stress"
    assert "0.1 ppm" in best("i3") and "3.4 mg/L" in best("i3")


def test_c1_power_cut():
    hours = hours_until_o2(2.0)
    assert hours == approx(14.29, abs=0.01) and hours < 16
    assert "14 hours" in best("c1")


def test_c2_more_plants_vs_longer_nights():
    rise = ammonia_rise_per_day(BIG_FISH_LOAD, substrate_capacity(), plant_uptake(bunches=8))
    dawn = o2_after_dark(10, bunches=8)
    long_night = o2_after_dark(15, bunches=4)
    assert rise == 0
    assert dawn == approx(2.4) and o2_band(dawn) == "stress"
    assert long_night == approx(1.6) and o2_band(long_night) == "lethal"
    assert "2.4 mg/L" in best("c2")


def test_c3_numbers_only():
    # Only the numbers in option C are checked, not its "only" claim
    # (a 50% water change also works; c3 is kept as written by decision).
    assert effective(2.4, gh=3) == approx(4.8)
    assert ammonia_band(effective(2.4, gh=6)) == "lethal"
    assert effective(2.4, gh=11) == approx(1.2)
    assert ammonia_band(effective(2.4, gh=11)) == "stress"
    assert "1.2 ppm" in best("c3") and "2.4 ppm" in best("c3")


def test_c2_api_question_is_standalone():
    q = ITEMS["c2"]["api_question"]
    assert "same" not in q
    for fact in ("2 large air-breathing fish", "14 WU/day", "0.2 ppm a day", "4 plant bunches"):
        assert fact in q
