from contracts.schemas import ObjectType
from teams.jersey import TemporalRoleSmoother


def test_role_smoother_still_supports_optional_coach_mode():
    smoother = TemporalRoleSmoother(
        window_size=3,
        min_observations=2,
        switch_observations=3,
    )

    assert smoother.update(7, ObjectType.COACH) is ObjectType.PLAYER
    assert smoother.update(7, ObjectType.COACH) is ObjectType.COACH
