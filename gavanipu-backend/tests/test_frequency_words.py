from rag.verify import frequencies


def test_short_forms():
    assert frequencies("1 tablet OD") == {"1/day"}
    assert frequencies("1 tablet BD") == {"2/day"}
    assert frequencies("1 tablet TDS") == {"3/day"}


def test_times_of_day():
    assert frequencies("morning and night") == {"2/day"}
    assert frequencies("morning, afternoon and night") == {"3/day"}