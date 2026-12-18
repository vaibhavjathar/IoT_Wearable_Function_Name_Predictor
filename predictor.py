"""Train locally from the published catalog. Never unpickle opaque artifacts."""
import csv
import unicodedata
import re
from pathlib import Path
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ALIASES = {"running":["run","jogging"], "walking":["walk"], "cycling":["bike ride","biking"],
           "blood oxygen":["spo2","oxygen saturation"],"heart rate":["pulse"],
           "hrv":["heart rate variability"],"capture image":["camera"],
           "strength training":["weights"], "swimming":["swim"], "skipping":["jump rope"]}
ACTIONS = {"start":["start","begin","record","launch"],"stop":["finish","end","stop","complete"],
           "enable":["enable","turn on","activate","switch on"],
           "disable":["disable","turn off","deactivate","switch off"],
           "live":["live","monitor","current","stream","track"],
           "history":["show","history","get","summary","report"]}


def parts(name):
    tokens = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower().split()
    action = tokens.pop(0) if tokens[0] in ACTIONS else "history"
    return action, " ".join(tokens).removesuffix(" control")


def catalog():
    with Path(__file__).with_name("improved_functions_1.csv").open(encoding="utf-8-sig") as file:
        for item in csv.DictReader(file):
            name = item["function_name"]
            action, label = parts(name)
            yield item["description"], name
            for phrase in [label, *ALIASES.get(label, [])]:
                for verb in ACTIONS[action]:
                    yield f"{verb} {phrase}", name
                    yield f"{verb} my {phrase} " + ("workout" if action in ("start","stop") else "data"), name


@lru_cache(maxsize=1)
def train():
    examples, labels = zip(*catalog())
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=4000, sublinear_tf=True)
    x = vec.fit_transform(examples)
    strength = {"alpha": 1/24} if "alpha" in LogisticRegression().get_params() else {"C": 24}
    model = LogisticRegression(**strength, solver="lbfgs", max_iter=220, random_state=0)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        model.fit(x, labels)
    return vec, model


@lru_cache(maxsize=1)
def target_matcher():
    # Match the longest phrase first so "heart rate variability" counts as HRV only.
    terms = {}
    for name in train()[1].classes_:
        _, label = parts(name)
        for phrase in (label, *ALIASES.get(label, [])):
            terms[phrase] = label
    alternatives = "|".join(map(re.escape, sorted(terms, key=len, reverse=True)))
    return re.compile(r"\b(?:" + alternatives + r")\b"), terms


def predict(command):
    vec, model = train()
    command = unicodedata.normalize("NFKC", command).replace("’", "'").replace("‘", "'")
    query = re.sub(r"[^a-z0-9']+", " ", command.lower()).strip()
    values = model.predict_proba(vec.transform([query]))[0]
    top = np.argsort(-values)[:3]
    ranking = [(str(model.classes_[i]), float(values[i])) for i in top]
    choice, score = ranking[0]
    action, label = parts(choice)
    mentions = {verb for verb, patterns in ACTIONS.items() if any(
        re.search(r"\b"+pattern+r"\b", query) for pattern in patterns)}
    pattern, terms = target_matcher()
    targets = {terms[match.group()] for match in pattern.finditer(query)}
    reason = None
    if re.search(r"\b(no|not|never|don't|dont|cancel|instead|except|if|unless|without|avoid|when|after|before|until|later|tomorrow|tonight)\b", query):
        reason = "Negated or conditional command"
    elif re.search(r"\b(?:in|at|every)\s+(?:\d+|one|two|three|four|five|ten)\b", query):
        reason = "Scheduled commands are unsupported"
    elif len(targets) > 1:
        reason = "Multiple targets"
    elif label not in targets:
        reason = "No matching target"
    elif len(mentions.intersection({"start","stop","enable","disable"})) > 1:
        reason = "Conflicting actions"
    elif action not in mentions or score < .32 or score-ranking[1][1] < .13:
        reason = "Unclear intent or low score"
    return {"function": None if reason else choice, "reason": reason, "ranking": ranking}
