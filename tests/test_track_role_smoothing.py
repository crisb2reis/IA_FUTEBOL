"""Regression: one person track keeps one role per segment (no player/referee duplicates)."""

from pitchvision.tracking import TrackedEntity, smooth_track_roles


def _ent(track_id: int, role: str) -> TrackedEntity:
    return TrackedEntity(track_id=track_id, role=role, xyxy=(0.0, 0.0, 10.0, 20.0), confidence=0.9)


def test_track_flipping_between_player_and_referee_gets_majority_role() -> None:
    frames = [[_ent(36, "player")] for _ in range(10)]
    frames[3] = [_ent(36, "referee")]
    frames[7] = [_ent(36, "referee")]

    smooth_track_roles(frames)

    roles = {e.role for ents in frames for e in ents}
    assert roles == {"player"}


def test_each_track_is_resolved_independently_and_ball_is_untouched() -> None:
    frames = [
        [_ent(1, "player"), _ent(2, "referee"), _ent(-1, "ball")],
        [_ent(1, "player"), _ent(2, "referee"), _ent(-1, "ball")],
        [_ent(1, "referee"), _ent(2, "referee"), _ent(-1, "ball")],
    ]

    smooth_track_roles(frames)

    assert [e.role for e in frames[2]] == ["player", "referee", "ball"]
    assert all(ents[-1].role == "ball" for ents in frames)


def test_tie_goes_to_higher_priority_role() -> None:
    frames = [[_ent(5, "referee")], [_ent(5, "player")]]

    smooth_track_roles(frames)

    assert [ents[0].role for ents in frames] == ["player", "player"]


def test_goalkeeper_is_kept_when_it_is_the_majority() -> None:
    frames = [[_ent(9, "goalkeeper")] for _ in range(3)] + [[_ent(9, "player")]]

    smooth_track_roles(frames)

    assert {ents[0].role for ents in frames} == {"goalkeeper"}
