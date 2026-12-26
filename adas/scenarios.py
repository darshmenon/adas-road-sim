"""Fixed test scenarios, loosely inspired by Euro NCAP style cases (no compliance claimed)."""
from .env import Scenario
from .road import Road

LANE_WIDTH = 3.5


def _straight(length=1000.0):
    return Road([(length, 0.0)], lane_width=LANE_WIDTH)


def straight_lane_keep():
    """Recover from a 0.6 m offset and hold the centre at set speed."""
    return Scenario(name="straight_lane_keep", road=_straight(), ego_speed=22.0,
                    set_speed=25.0, init_offset=0.6)


def curved_lane_keep():
    """S-bends up to 1/125 m at about 22 m/s."""
    road = Road([(60, 0.0), (120, 0.006), (80, 0.0), (120, -0.008), (60, 0.0),
                 (100, 0.008), (100, -0.005), (260, 0.0)], lane_width=LANE_WIDTH)
    return Scenario(name="curved_lane_keep", road=road, ego_speed=22.0, set_speed=22.0)


def cruise_slow_lead():
    """Approach and follow a slower, constant-speed lead."""
    return Scenario(name="cruise_slow_lead", road=_straight(), ego_speed=25.0,
                    set_speed=25.0, lead_gap=80.0, lead_speed=15.0)


def lead_hard_brake():
    """Lead at 30 m brakes at 6 m/s^2 to a standstill."""
    return Scenario(name="lead_hard_brake", road=_straight(), ego_speed=20.0,
                    set_speed=20.0, lead_gap=30.0, lead_speed=20.0,
                    lead_events=[(5.0, -6.0, 0.0)])


def cut_in():
    """A vehicle 10 m/s slower appears 15 m ahead (needs at least 3.3 m/s^2)."""
    return Scenario(name="cut_in", road=_straight(), ego_speed=25.0, set_speed=25.0,
                    cut_in=(5.0, 15.0, 15.0))


def stopped_vehicle():
    """Stationary vehicle first seen at the 120 m sensor range, ego at 25 m/s."""
    return Scenario(name="stopped_vehicle", road=_straight(), ego_speed=25.0,
                    set_speed=25.0, lead_gap=180.0, lead_speed=0.0)


def pedestrian_crossing():
    """At 50 km/h a pedestrian steps out from the right when the ego is 45 m away."""
    return Scenario(name="pedestrian_crossing", road=_straight(), ego_speed=13.9,
                    set_speed=13.9, pedestrian=(150.0, 45.0, 1.5))


def speed_limit_change():
    """90 km/h, then a 50 km/h zone at 300 m and 80 km/h again from 550 m."""
    return Scenario(name="speed_limit_change", road=_straight(), ego_speed=25.0,
                    set_speed=25.0, speed_limits=[(300.0, 13.9), (550.0, 22.2)])


SCENARIOS = {f.__name__: f for f in (
    straight_lane_keep, curved_lane_keep, cruise_slow_lead,
    lead_hard_brake, cut_in, stopped_vehicle, pedestrian_crossing,
    speed_limit_change)}

# Minimum distance (m) the ego must cover to pass, so that simply parking is not a pass.
MIN_DISTANCE = {
    "straight_lane_keep": 600.0,
    "curved_lane_keep": 550.0,
    "cruise_slow_lead": 400.0,
    "lead_hard_brake": 100.0,
    "cut_in": 350.0,
    "stopped_vehicle": 150.0,
    "pedestrian_crossing": 250.0,
    "speed_limit_change": 450.0,
}
