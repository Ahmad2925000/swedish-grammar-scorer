import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from corrupt import corrupt, score_for  # noqa: E402

TEXT = ("Kommunen har beslutat att bygga en ny förskola i stadsdelen, "
        "och arbetet beräknas vara klart till hösten nästa år.")


def test_deterministic():
    assert corrupt(TEXT, 3, random.Random(1)) == corrupt(TEXT, 3, random.Random(1))


def test_changes_text_and_reports_errors():
    for seed in range(50):
        bad, errs = corrupt(TEXT, 2, random.Random(seed))
        assert errs and bad != TEXT


def test_score_range_and_ordering():
    assert score_for(0) == 0.95
    s1, s3 = score_for(1), score_for(3)
    assert 0.05 <= s3 < s1 < 0.95


def test_no_empty_output():
    for seed in range(100):
        bad, _ = corrupt("Hej då.", 3, random.Random(seed))
        assert bad.strip()


def test_is_clean_filters_wikipedia_artefacts():
    from build_dataset import is_clean
    assert is_clean("Amager är en dansk ö i Öresund.")
    assert not is_clean("Alingsås () är en tätort i Västergötland.")
    assert not is_clean("Astronomi ( ; bokstavligen stjärnornas lag) är vetenskapen.")
    assert not is_clean("Aristoteles (grekiska: Ἀριστοτέλης) föddes 384 f.Kr.")
