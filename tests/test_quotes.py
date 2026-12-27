import pytest

from guru import config
from guru.eval.metrics import ItemResult, summarize
from guru.train.grpo import make_reward_fn
from guru.verify.quotes import QuoteIndex, sanskrit_key
from guru.verify.reward import reward

V247 = "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन। मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि॥४७॥"
V248 = "योगस्थः कुरु कर्माणि सङ्गं त्यक्त्वा धनञ्जय। सिद्ध्यसिद्ध्योः समो भूत्वा समत्वं योग उच्यते॥४८॥"
E247 = "Your right is to action alone, never to its fruits."
INDEX = QuoteIndex({"BG.2.47": [V247], "BG.2.48": [V248]},
                   {"BG.2.47": [E247], "BG.2.48": ["Steadfast in yoga, perform actions."]})


def _check(answer, cited=("BG.2.47",), question=""):
    q = INDEX.check(answer, list(cited), question)
    return len(q.verified), len(q.misattributed), len(q.invented), len(q.unmatched)


def test_scripts_and_spellings_share_a_key():
    assert sanskrit_key("कृष्ण") == sanskrit_key("kṛṣṇa") == sanskrit_key("Krishna")
    assert sanskrit_key("संगः") == sanskrit_key("सङ्गः")


@pytest.mark.parametrize("quote", [
    "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ।",
    "karmaṇy evādhikāras te mā phaleṣu kadācana",
    '"karmanye vadhikaraste ma phaleshu kadachana"',
    "*karmaṇyevādhikāraste mā phaleṣu kadācana*",
    "“कर्मण्येवाधिकारस्ते मा फलेषु … सङ्गोऽस्त्वकर्मणि”",
    f'"{E247}"',
])
def test_real_quotes_are_verified(quote):
    assert _check(f"BG 2.47 says:\n{quote}\n") == (1, 0, 0, 0)
    assert _check(f"BG 2.48 says:\n{quote}\n", ["BG.2.48"]) == (0, 1, 0, 0)


def test_changed_sanskrit_is_invented():
    assert _check("कर्मण्येवाधिकारस्ते फलेषु कदाचन") == (0, 0, 1, 0)       # "मा" (not) dropped
    assert _check("karmaṇy evādhikāras te phaleṣu kadācana") == (0, 0, 1, 0)


def test_unknown_english_is_reported_not_called_invented():
    assert _check('It says "work hard and expect nothing back".') == (0, 0, 0, 1)


@pytest.mark.parametrize("text", [
    "The terms *niṣkāma karma* and कर्मयोग matter here.",
    "कर्म में ही तुम्हारा अधिकार है, उसके फलों में कभी नहीं।",       # Hindi prose
    "श्रीमद्भगवद्गीता अध्याय २ श्लोक ४७",                        # a title
    "śrī bhagavān uvāca",
    "The word dharma has no single English equivalent.",
])
def test_not_a_quotation(text):
    assert _check(text) == (0, 0, 0, 0)


def test_repeating_the_question_is_not_inventing():
    fake = "सत्यं वद धर्मं चर नित्यम्"
    answer = f"No source: I find no verse reading “{fake}”."
    assert _check(answer, [], question=f"Which verse says {fake}?") == (0, 0, 0, 0)
    assert _check(answer, []) == (0, 0, 1, 0)


def test_reward_counts_quotes():
    ids, w = {"BG.2.47", "BG.2.48"}, config.load("pipeline")["reward"]
    good = "BG.2.47: “कर्मण्येवाधिकारस्ते मा फलेषु कदाचन”"
    fake = "BG.2.47: “कर्मण्येवाधिकारस्ते फलेषु कदाचन”"
    wrong = "BG.2.48: “कर्मण्येवाधिकारस्ते मा फलेषु कदाचन”"
    assert reward(good, True, ids, w, quotes=INDEX) == 1.0
    assert reward(fake, True, ids, w) == 1.0                      # citation check alone is fooled
    assert reward(fake, True, ids, w, quotes=INDEX) == -1.0
    assert reward(wrong, True, ids, w, quotes=INDEX) == 0.0
    assert reward("No source. " + fake, False, ids, w, quotes=INDEX) == -1.0
    fn = make_reward_fn(ids, w, INDEX)
    assert fn([good, fake], [True, True], question=["q", "q"]) == [1.0, -1.0]


def test_quote_errors_make_an_answer_wrong():
    def row(bad):
        return ItemResult("a", True, ["BG.2.47"], ["BG.2.47"], False, 0, None, 0.0, 1,
                          bad_quotes=bad)
    s = summarize([row(0), row(1)])
    assert s["accuracy"] == 0.5 and s["quote_error_rate"] == 0.5
    assert summarize([row(None)])["quote_error_rate"] is None
