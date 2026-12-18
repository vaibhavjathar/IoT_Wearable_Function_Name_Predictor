import pytest
from predictor import predict, train

@pytest.mark.parametrize("query,expected", [
    ("Please begin my yoga session","startYoga"),("Stop my running session now","stopRunning"),
    ("Can you enable music?","enableMusicControl"),("Please disable music","disableMusicControl"),
    ("monitor my pulse now","liveHeartRate"),("show my sleep history","sleep"),
    ("turn off camera","disableCaptureImageControl"),("start my bike ride now","startCycling"),
    ("start a spaceship", None), ("turn on the kitchen lights",None),
    ("do not start yoga",None),("start and stop yoga",None),("what time is it",None),("",None)])
def test_intents(query,expected):
    assert predict(query)["function"] == expected

def test_inventory():
    _, model = train()
    assert len(model.classes_) == 70


@pytest.mark.parametrize("command", [
    "don’t start yoga", "start yoga if possible", "start yoga unless busy",
    "start yoga tomorrow", "begin yoga in 10 minutes", "turn off music and camera",
    "start yoga and swimming", "start yoga after lunch", "start yoga at 6",
])
def test_ambiguous_requests_abstain(command):
    result = predict(command)
    assert result["function"] is None and result["reason"]


def test_nested_target():
    assert predict("show my heart rate variability")["function"] == "hrv"


def test_every_function_has_two_basic_routes():
    from predictor import parts
    for expected in train()[1].classes_:
        action, target = parts(expected)
        for command in (f"please {action} my {target}", f"{action} {target} now"):
            assert predict(command)["function"] == expected, command
