"""Day 3 lab: overfitting, bias and variance, and regularization, on food deliveries.

WHAT YOU NEED   Python 3 and NumPy (pip install numpy).
HOW TO RUN IT   python wiggly_curve.py
HOW LONG        Under a minute on an ordinary laptop. Steps 7 and 9 are the slow ones.

All the deliveries here are made up. We wrote the rule ourselves (8 minutes, plus 5 for every kilometre) and then we
gave each delivery some luck. That's why we can check what a model learned against the truth. At work you can't.

WHAT EACH STEP SHOWS
Day 3 has two videos, and this one file covers both. The question sheet beside it does too.

 Part 1 video, overfitting, bias and variance
  1. A curve that never misses, and what it says about a longer trip.
  2. Three new weeks. Which model stays calm when the luck changes?
  3. Bias and variance measured over thousands of weeks, and how they add up to the miss on new deliveries.
  4. The same sum with ten times the data.
  5. A true rule that bends, where the straight line loses.
  6. What happens to the bendy curve when we train it for longer.

 Part 2 video, regularization
  7. The weight from Day 2 that never stopped growing, and a small cost that stops it.
  8. L2 and L1 on one weight, small enough to do by hand.
  9. The two distances from Day 2, with a cost for large weights.
 10. Choosing the strength of the cost, and why the training miss can't do it.
 11. The curve from the video, taken apart into a line and a wiggle. Try any price you like.

WORDS USED IN THE CODE
  km, minutes   what we know, and what we want to guess
  luck          the part of a delivery nobody can guess, like a red light
  numbers       how many numbers a model can choose. 1 = flat guess, 2 = line, 5 = our bendy curve
  lam           lambda, how much a large weight costs. 0 means it costs nothing
  @             matrix multiplication in NumPy

Try changing the settings below one at a time. Guess what will happen to the curve first, then run it.
"""
import numpy as np

# ---------- Settings to play with ----------
LUCK = 3        # step 2 to 4: how much luck each delivery gets, in minutes. Try 1, then 6.
COPIES = 1      # step 3: how many deliveries we get at each distance in one week. Try 10.
WEEKS = 20000   # step 3: how many weeks we collect. Try 3: can you still trust the variance?
PRICES = (0, 5, 10, 15, 20, 30, 50)   # step 11: the price for a full dial. Put in any numbers you like.

KM = np.array([1, 2, 3, 4, 5], float)
MINUTES = np.array([14, 16, 23, 30, 32], float)      # the five deliveries from Day 2
NAMES = {1: "flat ", 2: "line ", 5: "curve"}


def true_rule(km):
    """The rule we made up. The models never get to see it."""
    return 8 + 5 * km


def columns(km, numbers):
    """What the model gets to work with: 1, km, km squared, km cubed, and so on. One column for each number it can choose."""
    # We measure from 3 km, the middle of our trips. It doesn't change the guesses, it only keeps the sums tidy.
    return np.column_stack([(km - 3) ** power for power in range(numbers)])


def fit(km, minutes, numbers):
    """The best weights for one week, or for many weeks at once (one row for each week)."""
    return minutes @ np.linalg.pinv(columns(km, numbers)).T


def guess(weights, km):
    """What a fitted model says for these distances."""
    return weights @ columns(np.atleast_1d(np.asarray(km, float)), weights.shape[-1]).T


# ---------- Regularization ----------
def l2_fit(X, y, lam):
    """Smallest value of: all the squared misses added up, plus lam times all the squared weights. (Also called ridge.)"""
    # We take the averages away first, so the bias b isn't charged. A large b only means that deliveries take long.
    Z, t = X - X.mean(0), y - y.mean()
    return np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ t)


def l1_fit(X, y, lam, rounds=20000):
    """The same, but the cost is lam times the size of each weight, without squaring. (Also called lasso.)"""
    # There's no exact formula for several weights, so we improve one weight at a time and go round and round.
    Z, t = X - X.mean(0), y - y.mean()
    w = np.zeros(X.shape[1])
    for _ in range(rounds):
        for j in range(len(w)):
            pull = Z[:, j] @ (t - Z @ w + Z[:, j] * w[j])      # how much the data wants this weight
            # L1 takes a fixed amount off that. If less than that is there, the weight is exactly zero.
            w[j] = np.sign(pull) * max(abs(pull) - lam / 2, 0) / (Z[:, j] @ Z[:, j])
    return w


# Day 2, step 4, week 3: the week with the strange weights. Saved here so you don't need the Day 2 file.
APP = np.array([
    8.2103, 3.4316, 9.1566, 6.6420, 1.5486, 2.5395, 2.3439, 5.5209,
    8.8583, 3.2523, 7.3445, 2.2124, 1.0735, 6.4040, 3.6588, 1.0388,
    8.7561, 1.6809, 4.4231, 7.7461, 8.0831, 7.0010, 5.1979, 8.8338,
    3.9066, 8.9034, 8.2836, 9.2671, 5.6834, 2.9358, 5.4660, 8.1491,
    5.3054, 4.9942, 3.9586, 8.8453, 6.9369, 9.9110, 5.7543, 6.2390,
])
GPS = np.array([
    8.4353, 3.5847, 9.2326, 6.4120, 1.5819, 2.5740, 2.2250, 5.6116,
    8.9694, 3.4507, 7.4251, 2.1323, 1.1329, 6.4925, 3.6442, 0.9613,
    8.7952, 1.8119, 4.3568, 7.9684, 8.0182, 6.8550, 5.2629, 9.0665,
    4.0302, 9.0028, 8.3213, 9.3181, 5.8839, 3.1141, 5.3576, 8.1530,
    5.3340, 4.9944, 3.9325, 8.8786, 6.9049, 9.8722, 5.6750, 6.0915,
])
TOOK = np.array([
    52.4183, 27.8092, 52.1906, 35.9433, 16.9336, 19.4363, 12.7262, 33.9218,
    49.1119, 29.9722, 48.1735, 25.3743, 12.2532, 33.5269, 28.0979, 12.4492,
    46.9901, 19.2752, 26.6849, 50.6278, 51.8412, 47.8284, 30.6830, 55.2699,
    28.6588, 56.5533, 47.8088, 57.6476, 40.2303, 21.5520, 35.0995, 52.7731,
    32.0941, 32.9356, 28.3148, 50.6252, 45.4136, 55.1152, 38.0599, 38.5828,
])


def main():
    # ========== PART 1 VIDEO: OVERFITTING, BIAS AND VARIANCE (steps 1 to 6) ==========

    # STEP 1. Five numbers can always go through five dots at five different distances, so the curve has no misses.
    # Look for: the misses say the curve is perfect. Then look at 6, 7 and 8 km, where it has never seen a delivery.
    print("1. THE CURVE THAT NEVER MISSES")
    line, curve = fit(KM, MINUTES, 2), fit(KM, MINUTES, 5)
    print("   misses of the line: ", *[f"{m:+.0f}" for m in MINUTES - guess(line, KM)])
    print(f"   biggest miss of the curve: {np.abs(MINUTES - guess(curve, KM)).max():.4f}")
    for km in (5, 6, 7, 8):
        print(f"   {km} km: line {guess(line, km)[0]:.0f} min, curve {guess(curve, km)[0]:.0f} min")

    # STEP 2. The rule stays the same, only the luck is new.
    # Look for: at 4 km the curve just repeats that week's delivery. The line hardly moves. The flat guess is steady too,
    # but the true time is 28, so it's too low every week. At 8 km the curves are all over the place.
    print("2. THREE NEW WEEKS (the true time at 4 km is 28, at 8 km it's 48)")
    three = np.round(true_rule(KM) + np.random.default_rng(1).normal(size=(3, 5)) * LUCK)
    for number, week in enumerate(three, 1):
        said = {n: fit(KM, week, n) for n in (1, 2, 5)}
        print(f"   week {number}, deliveries", *[f"{m:.0f}" for m in week],
              "| at 4 km:", ", ".join(f"{NAMES[n].strip()} {guess(w, 4)[0]:.1f}" for n, w in said.items()),
              f"| at 8 km: line {guess(said[2], 8)[0]:.0f}, curve {guess(said[5], 8)[0]:.0f}")

    # STEP 3. We train every model on every week, and then we look at all its guesses together.
    #   bias^2     how far the average guess is from the truth, squared
    #   variance   how much the guesses move from week to week
    #   luck       LUCK squared. Every model pays this on a new delivery, even a perfect one
    # The first numbers are worked out exactly, and they're the ones in the video. "measured" comes from new deliveries,
    # so it can be off by a little.
    # Look for: the training miss only goes down, but the miss on new deliveries is lowest for 2 numbers, the line.
    rng = np.random.default_rng(3)

    def table(copies, weeks):
        km = np.repeat(KM, copies)
        truth, rows = true_rule(km), len(km)
        seen = truth + rng.normal(size=(weeks, rows)) * LUCK       # the deliveries we train on
        new = truth + rng.normal(size=(weeks, rows)) * LUCK        # new ones, at the same distances
        for n in (1, 2, 3, 4, 5):
            # If we train on the truth, without any luck, we get the average guess. So this is the bias.
            bias2 = ((guess(fit(km, truth, n), km) - truth) ** 2).mean()
            # Every number a model can choose picks up one share of the luck. More rows make each share smaller.
            variance = LUCK ** 2 * n / rows
            training = bias2 + LUCK ** 2 * (rows - n) / rows
            guesses = guess(fit(km, seen, n), km)
            print(f"   {n} numbers {NAMES.get(n, '     ')} training {training:5.1f} | bias^2 {bias2:4.1f} + variance {variance:4.1f}"
                  f" + luck {LUCK ** 2} = {bias2 + variance + LUCK ** 2:5.1f} on new ones"
                  f" (measured: variance {guesses.var(0).mean():.1f}, new {((guesses - new) ** 2).mean():.1f})")

    print(f"3. BIAS AND VARIANCE ({WEEKS} weeks, {5 * COPIES} deliveries a week, luck {LUCK})")
    table(COPIES, WEEKS)

    # STEP 4. Ten deliveries at each distance. The luck mostly cancels out, so there's much less of it to copy.
    # Look for: the curve gets a lot better and the flat guess hardly changes. More data can't fix bias.
    print(f"4. TEN TIMES THE DATA (50 deliveries a week, luck {LUCK})")
    table(10, 2000)

    # STEP 5. The line won because the rule was a straight line. This rule bends, so now the line has bias too.
    # Look for: 5 numbers beat both 2 and 11. The best model depends on the rule and on how much data you have.
    print("5. A TRUE RULE THAT BENDS (12 deliveries from 1 to 10 km, luck 3)")
    x = np.linspace(1, 10, 12)
    bent = 8 + 5 * x + 6 * np.sin(0.9 * x)
    for n in (2, 5, 11):
        A = np.vander((x - 5.5) / 4.5, n)                    # squeezed between -1 and 1, or km to the power of 10 gets huge
        bias2 = ((A @ np.linalg.pinv(A) @ bent - bent) ** 2).mean()
        print(f"   {n:2d} numbers: bias^2 {bias2:4.1f} + variance {9 * n / 12:.1f} + luck 9 = {bias2 + 9 * n / 12 + 9:.1f} on new ones")

    # STEP 6. The bendy curve again, but trained by gradient descent from zero, so we can watch it on the way.
    # Look for: the training miss keeps falling. The miss on new deliveries falls, turns around, and climbs back to 18.
    print("6. TRAINING THE CURVE FOR LONGER (4000 weeks, luck 3)")
    r = np.random.default_rng(0)
    A = np.vander((KM - 3) / 2, 5)
    seen = true_rule(KM) + r.normal(0, 3, (4000, 5))
    new = true_rule(KM) + r.normal(0, 3, (4000, 5))
    W = np.zeros((4000, 5))
    for step in range(1, 10001):
        W -= 0.2 * 2 * ((W @ A.T - seen) @ A) / 5
        if step in (1, 10, 100, 1000, 10000):
            print(f"   {step:5d} steps: training {((W @ A.T - seen) ** 2).mean():5.1f}, new ones {((W @ A.T - new) ** 2).mean():5.1f}")

    # ========== PART 2 VIDEO: REGULARIZATION (steps 7 to 11) ==========

    # STEP 7. Day 2's clean data: up to 4 km on time, from 5 km late. A steeper curve always scored a little better.
    # Now the loss is: average log loss + lam * w^2. A large weight has to earn its place.
    # Look for: with lam = 0 the weight keeps climbing. With 0.01 it settles, and the model is less sure of itself.
    print("7. THE WEIGHT THAT NEVER STOPPED")
    km8 = np.arange(1, 9, dtype=float)
    late = (km8 > 4.5).astype(float)
    for lam in (0, 0.01):
        w = b = 0.0
        for step in range(1, 100001):
            p = 1 / (1 + np.exp(-(w * km8 + b)))
            w, b = w - 0.1 * (((p - late) * km8).mean() + 2 * lam * w), b - 0.1 * (p - late).mean()
            if step in (1000, 10000, 100000):
                print(f"   lam {lam}, {step:6d} steps: w = {w:.2f}, chance of late at 5 km {100 / (1 + np.exp(-(5 * w + b))):.0f}%")

    # STEP 8. The five deliveries again, with one weight. Day 2 gave us 50 on top and 10 underneath, so w = 50 / 10 = 5.
    #   L2 adds lam underneath:            w = 50 / (10 + lam)
    #   L1 takes half of lam off the top:  w = (50 - lam / 2) / 10, and it stops at zero
    # Look for: L2 gets small but never reaches zero. L1 does, at lam = 100.
    # The lam here can't be compared with step 7. There the loss is an average, here the misses are added up.
    print("8. ONE WEIGHT, TWO KINDS OF COST")
    for lam in (0, 10, 50, 100):
        print(f"   lam {lam:3d}: L2 gives {l2_fit(KM[:, None], MINUTES, lam)[0]:.2f}, L1 gives {l1_fit(KM[:, None], MINUTES, lam, 1)[0]:.2f}")

    # STEP 9. The app distance and the GPS distance nearly agree, so without a cost their weights run away from each other.
    # Look for: L2 shares the credit between the two. L1 can drop one of them completely.
    # Both sums stay a little under 5, because the cost pulls every weight towards zero. That's bias, added on purpose.
    print("9. DAY 2'S TWO DISTANCES (true: 5 minutes per km between them)")
    two = np.column_stack([APP, GPS])
    for lam in (0, 1, 10):
        a, c = l2_fit(two, TOOK, lam), l1_fit(two, TOOK, lam)
        print(f"   lam {lam:2d}: L2 app {a[0]:+.1f}, gps {a[1]:+.1f}, sum {a.sum():.2f} | L1 app {c[0]:+.1f}, gps {c[1]:+.1f}, sum {c.sum():.2f}")

    # STEP 10. A bendy model with 7 numbers and only 20 deliveries. Which lam should it use?
    # We can't ask the training miss, because a cost can only make it worse, so it always wants lam = 0.
    # Cross-validation: cut the rows into 5 parts, hide one part, train on the other four, score the hidden one.
    # Do that 5 times so every part gets hidden once, and take the average.
    # We don't use Day 2's five deliveries here. They happen to sit exactly on a smooth curve, so they'd fool the test.
    print("10. CHOOSING THE COST WITH CROSS-VALIDATION (20 deliveries, 7 numbers, 5 parts)")
    r = np.random.default_rng(2)
    x = r.uniform(1, 10, 20) / 5 - 1
    y = 8 + 25 * (x + 1) + r.normal(0, 3, 20)                 # the same rule, 8 + 5 km, with km squeezed as in step 5
    powers = np.column_stack([x ** p for p in range(1, 7)])
    part = np.arange(20) % 5

    def score(train, test, lam):
        # The scaling comes from the training rows only. Using all the rows would be the leak from Day 1.
        mean, size = powers[train].mean(0), powers[train].std(0)
        X = (powers - mean) / size
        w = l2_fit(X[train], y[train], lam)
        return ((y[train].mean() + X[test] @ w - y[test]) ** 2).mean()      # the scaled columns average zero on the training rows

    everything = np.full(20, True)
    for lam in (0, 0.01, 0.1, 1, 10, 100):
        hidden = np.mean([score(part != f, part == f, lam) for f in range(5)])
        print(f"   lam {lam:<5}: training {score(everything, everything, lam):6.1f}, hidden parts {hidden:6.1f}")

    # STEP 11. The curve from the video. It's the straight line plus one wiggle, so it only has two weights:
    # the slope (5) and the wiggle (1). Both pay the same price, as in the video. The starting time b doesn't pay.
    # The misses are squared and added up for one week of five deliveries.
    #   hidden weeks   the three weeks from step 2, on average
    #   many weeks     the average over endless new weeks, worked out exactly: the gap to the truth, plus the luck
    # Look for: with L1 the wiggle is exactly zero from a price of 20. Below that, some of it is still there.
    # With L2 it gets small, but it never goes away.
    # Then compare 10 with 20 under L1. From 1 to 5 km, 10 is a little better over many weeks. Now look at 8 km.
    # All these weeks stop at 5 km, so their scores can't warn you about a longer trip.
    # The L2 numbers aren't the ones from the video. There only the wiggle paid at first, and here the slope pays too.
    print("11. THE LINE, THE WIGGLE AND ANY PRICE YOU LIKE (the true time at 8 km is 48)")

    def shapes(km):
        d = np.atleast_1d(np.asarray(km, float)) - 3
        return np.column_stack([d, (17 * d - 5 * d ** 3) / 6])      # the line, and the wiggle at full size

    for name, method in (("L1", l1_fit), ("L2", l2_fit)):
        for lam in PRICES:
            w = method(shapes(KM), MINUTES, lam)
            says = MINUTES.mean() + shapes(KM) @ w
            hidden = ((three - says) ** 2).sum(1).mean()
            many = ((says - true_rule(KM)) ** 2).sum() + 5 * LUCK ** 2
            print(f"   {name} price {lam:3}: slope {w[0]:.2f}, wiggle {w[1]:.2f} | old week {((MINUTES - says) ** 2).sum():5.1f}, hidden weeks {hidden:5.1f},"
                  f" many weeks {many:5.1f} | 8 km: {MINUTES.mean() + (shapes(8) @ w)[0]:.0f} min")


if __name__ == "__main__":
    main()
