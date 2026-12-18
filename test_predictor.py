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
