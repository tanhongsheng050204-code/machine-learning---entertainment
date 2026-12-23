"""Text cleaning shared by training and the app, so both treat input identically."""
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^<>]{1,500}>")  # bounded, so odd input cannot make it slow
# Reviewers often announce spoilers themselves ("SPOILER ALERT", "WARNING: contains spoilers").
# Removing the whole phrase makes the model learn from the content instead of copying the
# reviewer's own warning. The same words elsewhere ("on high alert") are kept.
_SPOILER = re.compile(
    r"\b(?:(?:alerts?|warnings?|beware|contains?|containing|includes?|may|might|possible|potential|"
    r"major|minor|mild|some|big|huge|of|the|this|review|comment)\W+){0,6}"
    r"spoil\w*"
    r"(?:\W+(?:alerts?|warnings?|ahead|below|follows?|following|beware|coming|spoil\w*)\b){0,4}",
    re.IGNORECASE)
# Joins such as "life sentence.After opening" are common in the raw data.
_GLUED = re.compile(r"(?<=[a-z][.!?])(?=[A-Z])")


def clean_keep_warnings(text):
    text = _TAG.sub(" ", _URL.sub(" ", text))
    return _GLUED.sub(" ", text).lower()


def clean(text):
    return _SPOILER.sub(" ", clean_keep_warnings(text))
