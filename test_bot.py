"""Offline checks: python test_bot.py  (no keys, no network needed)."""
import random
import bot


def q(kind, lo, hi, open_lo, open_hi, zero=None, count=200):
    return {"type": kind, "open_lower_bound": open_lo, "open_upper_bound": open_hi,
            "scaling": {"range_min": lo, "range_max": hi, "zero_point": zero, "inbound_outcome_count": count}}


def test_curves():
    random.seed(7)
    n = 0
    for _ in range(4000):
        kind = random.choice(["numeric", "numeric", "discrete"])
        lo = random.choice([-135, 0, 0.095, 1, 4_000_000, -0.5])
        hi = lo + random.choice([0.71, 16, 270, 1000, 6_000_000])
        zero = None
        if kind == "numeric" and lo > 0 and random.random() < 0.3:
            zero = 0                                         # log-scaled question
        count = random.choice([3, 16, 71, 200]) if kind == "discrete" else 200
        question = q(kind, lo, hi, random.random() < 0.5, random.random() < 0.5, zero, count)
        # answers of every shape: tight, wide, partly or wholly outside the scale, repeated values
        centre = lo + (hi - lo) * random.uniform(-0.6, 1.6)
        width = (hi - lo) * random.choice([0.0, 0.0001, 0.01, 0.2, 1.5])
        vals = sorted(centre + width * random.uniform(-1, 1) for _ in range(8))
        pcts = dict(zip([5, 10, 20, 40, 60, 80, 90, 95], vals))
        cdf = bot.build_cdf(pcts, question)
        bot.check_cdf(cdf, question)
        n += 1
    print(f"curve builder: {n} random cases passed")


def test_parsers():
    assert bot.parse_probability("blah 40% blah\nProbability: 7%") == 7
    assert bot.parse_probability("Probability: **0.2%**") == 1          # clamped to 1..99
    assert bot.parse_probability("Probability: 100%") == 99
    got = bot.parse_percentiles("Percentile 5: 1,200\nPercentile 10: 1,300.5\nPercentile 20: 1400\nPercentile 40: -3")
    assert got == {5: 1200.0, 10: 1300.5, 20: 1400.0, 40: -3.0}
    opts = ["0", "1", "2 or more", "Democratic Party"]
    text = "In 2021: 10% of cases...\n0: 50%\n1: 30%\n- **2 or more**: 15%\nDemocratic Party: 5"
    assert bot.parse_options(text, opts) == [50.0, 30.0, 15.0, 5.0]
    fixed = bot.fix_units({5: 7.1, 50: 7.9, 95: 8.8}, 4_000_000, 10_000_000)
    assert fixed[50] == 7_900_000, fixed                               # trillions-vs-millions slip repaired
    same = bot.fix_units({5: 3_000_000, 50: 7_900_000, 95: 12_000_000}, 4_000_000, 10_000_000)
    assert same[50] == 7_900_000                                       # sensible answers are left alone
    far = bot.fix_units({5: 55, 50: 60, 95: 70}, 10, 50)
    assert far[50] == 60                                               # just out of range is not a unit slip
    p = bot.normalise([100, 0, 0])
    assert abs(sum(p) - 1) < 1e-9 and min(p) >= 0.004
    print("answer readers: passed")


def test_queries():
    qs = bot.search_queries("Will WHO publish a Disease Outbreak News item on the Telangana Nipah outbreak before 27 December 2026?")
    assert qs and all(len(x) > 5 for x in qs), qs
    print("search queries:", qs)


if __name__ == "__main__":
    test_curves()
    test_parsers()
    test_queries()
    print("ALL CHECKS PASSED")
