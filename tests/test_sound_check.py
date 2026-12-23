from eunomos.engine.sound_check import sound_problems

GOOD = {"mix_LUFS_before": -26.0, "linear_gain_dB": 10.0, "min_gain_dB": -4.0}
TRACK = {"LUFS": -20.0, "est_vs_rest_LU": -5.0}


def _sections(*levels, mono=-0.2):
    return {"sections": [{"段落": str(i), "RMS_dB": x} for i, x in enumerate(levels, 1)], "mono_loss_dB": mono}


def test_a_good_mix_has_no_problems():
    assert sound_problems(GOOD, _sections(-26, -15), {"A": TRACK, "B": TRACK}) == []


def test_each_problem_is_named():
    said = "；".join(sound_problems(
        {"mix_LUFS_before": -40.0, "linear_gain_dB": 5.0, "min_gain_dB": -11.0}, _sections(-40, -15, mono=-5),
        {"A": TRACK, "靜": {"LUFS": None, "est_vs_rest_LU": None}, "埋": {"LUFS": -50.0, "est_vs_rest_LU": -30.0}},
    ))
    for part in ("小聲", "變扁", "靜", "埋", "段落：1", "單喇叭"):
        assert part in said
