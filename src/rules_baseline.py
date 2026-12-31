"""Keyword-rule baseline: the 'count cue words in pandas' approach.

This is the "before" system in the comparison. It assigns each post to the
emotion whose cue list matches the most words; ties and zero matches fall back
to `joy`, the most common class in the training data.

It is deliberately simple, because the point of the project is to measure what
that simplicity costs.
"""
import re

LABELS = ["anger", "joy", "optimism", "sadness"]

CUE_WORDS = {
    "anger": ["angry", "anger", "mad", "hate", "furious", "annoyed", "annoying", "pissed",
              "rage", "stupid", "idiot", "wtf", "sick of", "fed up", "disgusting",
              "ridiculous", "shut up", "damn", "hell", "fuck", "suck", "worst", "useless",
              "trash", "garbage", "asshole", "bullshit"],
    "joy": ["happy", "joy", "excited", "love", "loved", "loving", "awesome", "amazing",
            "great", "wonderful", "yay", "haha", "lol", "fun", "glad", "enjoy", "enjoying",
            "fantastic", "beautiful", "best", "cute", "smile", "laugh", "celebrate",
            "blessed", "grateful", "thank"],
    "optimism": ["hope", "hopeful", "optimistic", "will be", "looking forward", "cant wait",
                 "can't wait", "soon", "tomorrow", "future", "believe", "confident",
                 "positive", "better", "improve", "opportunity", "dream", "goal", "wish",
                 "pray", "fingers crossed", "next year", "going to"],
    "sadness": ["sad", "sadness", "cry", "crying", "tears", "miss", "missing", "lonely",
                "alone", "depressed", "depressing", "hurt", "hurts", "pain", "sorry",
                "unfortunately", "lost", "loss", "grief", "broken", "heartbroken",
                "disappointed", "disappointing", "tired", "exhausted", "empty", "wish i"],
}

_PATTERNS = {
    label: [re.compile(r"\b" + re.escape(w) + r"\b") if " " not in w else re.compile(re.escape(w))
            for w in words]
    for label, words in CUE_WORDS.items()
}


def predict(text: str) -> str:
    lowered = text.lower()
    scores = {label: sum(1 for p in pats if p.search(lowered)) for label, pats in _PATTERNS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "joy"
