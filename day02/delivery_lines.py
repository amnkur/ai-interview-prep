"""Day 2 lab: linear and logistic regression from scratch, on food deliveries.

WHAT YOU NEED   Python 3 and NumPy (pip install numpy).
HOW TO RUN IT   python delivery_lines.py
HOW LONG        Under a minute on an ordinary laptop. Steps 3 and 8 are the slow ones.

All the deliveries here are made up. We wrote the rule ourselves (every kilometre takes 5 minutes, plus 8 minutes
before the driver leaves), so whenever the model tells us something, we can check it against the truth.

WHAT EACH STEP SHOWS
Day 2 has two videos, and this one file covers both. The question sheet beside it does too.

 Part 1 video, linear regression
  1. A line through five deliveries, found with the exact formula and then again by walking downhill.
  2. Why the exact formula gets too heavy when there are many columns.
  3. What goes wrong when long trips are harder to guess than short ones, and how to repair it.
  4. Why a weight can come out negative when two columns say nearly the same thing.

 Part 2 video, logistic regression
  5. Why a straight line is the wrong shape for a yes or no question.
  6. Logistic regression, which fixes that.
  7. Why we score it with log loss, and a check of the two slopes used in the proof.
  8. Data where the weight keeps growing and never settles.

 After both
  9. A small look ahead to Day 3.

WORDS USED IN THE CODE
  x        what we know (the distance)            y   what we want to guess (minutes, or late = 1 / on time = 0)
  w        the weight, how much one more km adds  b   the bias, the guess when the distance is 0
  p        a chance between 0 and 1               z   w * x + b, before it is bent into a chance
  rate     how big a step we take downhill        @   matrix multiplication in NumPy

Try changing the settings below one at a time. Guess what will happen first, then run it.
"""
import time
import numpy as np

# ---------- Settings to play with ----------
GPS_NOISE = 0.1     # step 4: how far the GPS distance is from the app distance, in km. Try 1.0, the one from the video.
WEEK_SIZE = 40      # step 4: deliveries in one week. Try 400: does more data calm the two weights down?
SEED = 2            # the starting point for the random numbers. Keep 2 to get the numbers you hear in the video.


# ---------- The five deliveries, and two ways to fit a line ----------
KM = np.array([1, 2, 3, 4, 5], float)
MINUTES = np.array([14, 16, 23, 30, 32], float)


def fit_line(x, y):
    """The exact formula for one column. No steps and no guessing, it gives the best line straight away."""
    # How far is each delivery from the average? We work from the averages because the best line always goes
    # through the point (average distance, average time).
    dx, dy = x - x.mean(), y - y.mean()
    # Top: do distance and time move together? Bottom: how spread out are the distances?
    # Dividing one by the other gives minutes per kilometre.
    w = (dx * dy).sum() / (dx ** 2).sum()
    # The line has to pass through the averages, and that leaves only one possible starting value.
    return w, y.mean() - w * x.mean()


def descend_line(x, y, rate=0.01, steps=5000):
    """The same line, found by walking downhill (gradient descent). Returns w and b after every step."""
    w = b = 0.0                      # start anywhere, zero is the easy choice
    path = [(w, b)]
    for _ in range(steps):
        error = w * x + b - y        # how wrong is each guess right now? plus means too high
        # The slope of the mean squared error is 2 * average(error * x) for w, and 2 * average(error) for b.
        # The slope points uphill and we want to go down, so we subtract it.
        # Both are updated in one line so that b's step uses the same errors as w's step.
        w, b = w - rate * 2 * (error * x).mean(), b - rate * 2 * error.mean()
        path.append((w, b))
    return path


# ---------- Fitting with several columns, and saying how sure we are ----------
def fit_many(X, y):
    """The exact formula for any number of columns. Returns the weights and their standard errors."""
    # The column of ones is there for the bias: its "weight" gets added to every guess.
    A = np.column_stack([np.ones(len(X)), X])
    # A.T @ A is the square table from the video, with one row and one column per feature.
    inverse = np.linalg.inv(A.T @ A)
    weights = inverse @ A.T @ y
    # The average squared miss. We divide by rows minus weights because the line has already bent itself
    # towards these rows, so dividing by all the rows would make the misses look too small.
    spread = ((y - A @ weights) ** 2).sum() / (len(y) - A.shape[1])
    # A standard error says how much a weight would move about if we collected the data again.
    # This version trusts that the misses are the same size everywhere. Step 3 breaks that.
    return weights, np.sqrt(np.diag(inverse) * spread)


def robust_error(X, y, weights):
    """Standard errors that don't need the misses to be the same size everywhere (the version called HC3)."""
    A = np.column_stack([np.ones(len(X)), X])
    inverse = np.linalg.inv(A.T @ A)
    # How strongly each row pulls the line towards itself. Rows with unusual distances pull harder.
    lever = ((A @ inverse) * A).sum(1)
    # A row that pulls the line gets a small miss for free, so we scale its miss back up.
    miss = (y - A @ weights) / (1 - lever)
    # Each row now brings its own miss, where fit_many used one average miss for all of them.
    return np.sqrt(np.diag(inverse @ (A.T * miss ** 2) @ A @ inverse))


# ---------- Late or not ----------
KM8 = np.arange(1, 9, dtype=float)                        # eight deliveries, 1 to 8 km
LATE = np.array([0, 0, 0, 1, 0, 1, 1, 1], float)          # 1 = late, 0 = on time. 4 and 5 km are the mixed ones


def sigmoid(z):
    """Bends any number into a chance between 0 and 1. z = 0 becomes exactly one half."""
    return 1 / (1 + np.exp(-z))


def fit_logistic(x, y, rate=0.1, steps=20000):
    """Logistic regression. There is no exact formula this time, so we have to walk downhill."""
    w = b = 0.0
    for _ in range(steps):
        p = sigmoid(w * x + b)       # the chance of late for every delivery
        # p - y is how wrong each chance was. With log loss, that is all the slope needs.
        w, b = w - rate * ((p - y) * x).mean(), b - rate * (p - y).mean()
    return w, b


def log_loss(w, b, x, y):
    """The average log loss, worked out from z and never from p."""
    # When the model is very sure, the computer rounds p to exactly 1, and then log(1 - p) is log(0).
    # This is the same loss written with z. logaddexp(0, z) means log(1 + e^z) without the rounding trouble.
    z = w * x + b
    return np.mean(np.logaddexp(0, z) - y * z)


def main():
    rng = np.random.default_rng(SEED)

    # ========== PART 1 VIDEO: LINEAR REGRESSION (steps 1 to 4) ==========

    # STEP 1. The same line, two ways.
    # Look for: the exact formula says 5 and 8, and the downhill walk ends at the same place.
    # Also notice that w shoots past 5 to about 6.2 within 10 steps, and then w and b need thousands more to settle.
    # The bottom of the valley is long and nearly flat, so the steps there get very small.
    print("1. FIVE DELIVERIES")
    w, b = fit_line(KM, MINUTES)
    error = w * KM + b - MINUTES
    print(f"   exact formula: {w:.2f} minutes per km + {b:.2f}; mean squared error {np.mean(error**2):.2f}")
    path = descend_line(KM, MINUTES)
    for step in (0, 1, 10, 100, 1000, 5000):
        print(f"   after {step:5d} steps downhill: w = {path[step][0]:.3f}, b = {path[step][1]:.3f}")

    # STEP 2. So why does anybody walk downhill, when the formula is right in one go?
    # The formula needs a square table with d rows and d columns, and then it has to solve it.
    # Look for: twice the columns means four times the memory. Your times will differ from ours, and from run to run.
    print("2. HOW THE EXACT FORMULA GROWS")
    for d in (1000, 2000, 4000):
        M = rng.normal(size=(d + 100, d))      # random numbers are fine here, we only want the size and the time
        G = M.T @ M                            # the square table
        v = rng.normal(size=d)
        t = time.perf_counter()
        np.linalg.solve(G, v)
        # Every number takes 8 bytes, and there are d * d of them.
        print(f"   {d} columns: {d*d*8/1e9:.3f} GB for the square table, solved in {time.perf_counter()-t:.2f} s")
    print(f"   100000 columns: {1e5**2*8/1e9:.0f} GB for the square table (not run)")

    # STEP 3. We break one assumption on purpose: that the misses are the same size everywhere.
    # "same spread" is the healthy case. In "growing spread", long trips are much harder to guess than short ones.
    # A 95% interval should hold the true slope in about 95 of 100 tries, so we try 4,000 times and count.
    # Look for: the average slope stays at 5 both times, so the line is fine. But the usual interval only holds the
    # truth about 89% of the time, so we'd be more sure than we should be. The robust one gets back close to 95%.
    print("3. WHEN THE SPREAD GROWS WITH DISTANCE (true slope 5, 200 deliveries, 4000 tries)")
    for name, spread in (("same spread", lambda x: 3 + 0 * x), ("growing spread", lambda x: 0.12 * x ** 2)):
        slopes, inside, robust = [], 0, 0
        for _ in range(4000):
            x = rng.uniform(1, 10, 200)
            y = 8 + 5 * x + rng.normal(size=200) * spread(x)
            weights, se = fit_many(x[:, None], y)
            slopes.append(weights[1])
            # 1.972 standard errors on each side is a 95% interval when 200 rows are used to find 2 weights.
            inside += abs(weights[1] - 5) < 1.972 * se[1]
            robust += abs(weights[1] - 5) < 1.972 * robust_error(x[:, None], y, weights)[1]
        print(f"   {name}: average slope {np.mean(slopes):.3f}; the 95% interval held the truth {inside/40:.1f}% of the time, robust {robust/40:.1f}%")

    # STEP 4. The strange number from the start of the video.
    # The app distance and the GPS distance are the same trip measured twice, so they nearly agree.
    # The model can see that a kilometre costs 5 minutes, but it can't tell which column should get the credit.
    # Look for, in each week:
    #   app and gps   they jump about, and the sign can flip, but the sum stays close to 5
    #   +/-           how unsure each weight is. With both columns it is huge, with the app alone it is small
    #   typical miss  about 3 minutes every week, so the predictions are fine
    #   1/(1-r^2)     how many times bigger the variance of a weight is because the two columns agree
    # Now set GPS_NOISE to 1.0 at the top. The columns agree less, so what should happen to the +/- numbers?
    print(f"4. TWO DISTANCES THAT ALMOST AGREE ({WEEK_SIZE} deliveries a week, true: 5 minutes per km)")
    for week in range(1, 7):
        app = rng.uniform(1, 10, WEEK_SIZE)
        gps = app + rng.normal(0, GPS_NOISE, WEEK_SIZE)
        y = 8 + 5 * app + rng.normal(0, 3, WEEK_SIZE)      # the truth, plus about 3 minutes of luck
        weights, se = fit_many(np.column_stack([app, gps]), y)
        # Test on 10,000 deliveries the model has never seen, because the 40 it learned from would flatter it.
        new = rng.uniform(1, 10, 10000)
        new_gps = new + rng.normal(0, GPS_NOISE, 10000)
        miss = weights[0] + weights[1] * new + weights[2] * new_gps - (8 + 5 * new + rng.normal(0, 3, 10000))
        one, se1 = fit_many(app[:, None], y)               # the same week, with the GPS column dropped
        r = np.corrcoef(app, gps)[0, 1]                    # 1 would mean the two columns move together perfectly
        # 2.026 and 2.024 play the same part as 1.972 above. They are a little bigger because 40 rows tell us less.
        print(f"   week {week}: app {weights[1]:+6.1f} (+/-{2.026*se[1]:.1f}), gps {weights[2]:+6.1f}, sum {weights[1]+weights[2]:.2f};"
              f" typical miss {np.sqrt((miss**2).mean()):.2f} min; app alone {one[1]:.2f} (+/-{2.024*se1[1]:.1f}); r = {r:.4f}, 1/(1-r^2) = {1/(1-r*r):.0f}")
        # The danger: it only works while the two agree. If the GPS is wrong one day, its big weight takes over.
        print(f"      the GPS reads 2 km too long: the prediction moves by {2*weights[2]:+.1f} minutes")
    # A perfect copy is worse. Miles are kilometres times a constant, so the third column tells us nothing new.
    # Rank counts the columns that bring something new. 2 of 3 means the square table can't be inverted.
    km = rng.uniform(1, 10, 40)
    X = np.column_stack([np.ones(40), km, km * 0.621371])
    print(f"   km and miles together: rank {np.linalg.matrix_rank(X)} of 3 columns")

    # ========== PART 2 VIDEO: LOGISTIC REGRESSION (steps 5 to 8) ==========

    # STEP 5. Now the question is "will it be late?". First we try the line we already have.
    # Look for: a chance below 0% and one above 100%, which can't mean anything.
    print("5. LATE OR NOT: A STRAIGHT LINE")
    lw, lb = fit_line(KM8, LATE)
    print(f"   at 1 km {100*(lw+lb):.1f}%, at 10 km {100*(10*lw+lb):.1f}%")

    # STEP 6. Keep the line, but bend its answer with the sigmoid so that it stays between 0 and 1.
    # Look for: 50% at 4.5 km, in the middle of the mixed deliveries. One more km multiplies the odds by 3.6.
    # The chance itself doesn't grow like that. It goes from 50% to 78% between 4.5 and 5.5 km.
    print("6. LATE OR NOT: LOGISTIC REGRESSION")
    w, b = fit_logistic(KM8, LATE)
    print(f"   w = {w:.4f}, b = {b:.4f}, 50% at {-b/w:.2f} km, odds multiply by {np.exp(w):.2f} per km, loss {log_loss(w,b,KM8,LATE):.4f}")
    for k in (1, 4, 4.5, 5, 5.5, 6, 10):
        z = w * k + b
        print(f"   {k} km: z = {z:+.2f}, chance of late {100*sigmoid(z):.1f}%")

    # STEP 7. The delivery was late. How badly should we score a model that gave "late" only a small chance?
    # Look for: the squared miss can't go above 1, so 1% and 0.01% score almost the same. Log loss keeps growing.
    # The push is how strongly training corrects the model. With the squared miss it nearly disappears exactly when
    # the model is sure and wrong. With log loss it stays close to 1.
    print("7. PUNISHING A CONFIDENT WRONG ANSWER (it was late)")
    for p in (0.5, 0.1, 0.01, 0.0001):
        print(f"   said {p}: squared {(1-p)**2:.3f}, log loss {-np.log(p):.2f};"
              f" push on z: squared {2*(1-p)*p*(1-p):.4f}, log loss {1-p:.4f}")

    # The proof in the video uses two slopes: (p - y) x, and then p (1 - p) x^2 for the slope of that slope.
    # We don't have to trust the algebra. Move w by a tiny amount h, see how much the loss changes, and compare.
    # Look for: both pairs of numbers match.
    x0, y0, w0, h = 3.0, 1.0, 0.4, 1e-4
    one = lambda v: np.logaddexp(0, v * x0) - y0 * v * x0       # the loss of one delivery when the weight is v
    p0 = sigmoid(w0 * x0)
    print(f"   slope {(one(w0+h)-one(w0-h))/(2*h):.5f} = (p-y)x {(p0-y0)*x0:.5f};"
          f" bend {(one(w0+h)-2*one(w0)+one(w0-h))/h**2:.4f} = p(1-p)x^2 {p0*(1-p0)*x0**2:.4f}")

    # STEP 8. Is there always a lowest point? Make the data cleaner: up to 4 km on time, from 5 km late, no mix.
    # Look for: the mixed data settles at w = 1.282. The clean data keeps growing, because a steeper curve always
    # fits a little better, so the loss gets closer to 0 without ever arriving.
    print("8. NO OVERLAP: THE WEIGHT NEVER SETTLES")
    split = (KM8 > 4.5).astype(float)
    for steps in (1000, 10000, 100000):
        a = fit_logistic(KM8, LATE, steps=steps)
        c = fit_logistic(KM8, split, steps=steps)
        print(f"   {steps:6d} steps: overlapping w = {a[0]:.3f}; separated w = {c[0]:.3f}, loss {log_loss(*c,KM8,split):.5f}")

    # STEP 9. Tomorrow's puzzle. A curve with five numbers to choose can go through all five deliveries.
    # Look for: a miss so close to zero that it's only rounding. Day 3 is about why that model is much worse.
    print("9. A LOOK AHEAD TO DAY 3")
    print("   five dots, no misses: a curve of degree 4 leaves", f"{np.abs(np.polyval(np.polyfit(KM, MINUTES, 4), KM) - MINUTES).max():.1e}")


if __name__ == "__main__":
    main()
