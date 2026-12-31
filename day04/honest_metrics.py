"""Day 4 lab: accuracy, precision, recall and F1, and what they hide, on a batch of clinic scans.

WHAT YOU NEED   Python 3 and NumPy (pip install numpy).
HOW TO RUN IT   python honest_metrics.py
HOW LONG        A few seconds on an ordinary laptop.

All the scans, products and ads here are made up. The main example is the board from the video: 100 scans in order of
how suspicious the model finds them. Number 1 is the most suspicious. Only four people are sick, and they sit at
numbers 1, 3, 5 and 16. The alarm line decides how many scans, counted from number 1, get called back.

WHAT EACH STEP SHOWS
Day 4 has two videos, and this one file covers both. The question sheet beside it does too.

 Part 1 video, precision, recall and F1
  1. An unplugged detector and a real one get the same accuracy.
  2. Recall and precision, while the alarm line moves.
  3. Why F1 has the shape it has: average, multiply, double, divide.
  4. A confusion matrix from Chip Huyen's book, worked through.
  5. A model that always gives the same answer, and one that flips a coin.
  6. F1 with three classes: macro, micro and weighted.
  7. F-beta, for when one mistake matters more. And the best line out of all of them.

 Part 2 video, choosing the line and comparing models
  8. Put a price on each mistake and let the prices choose the line.
  9. ROC-AUC and average precision, and what 9,900 extra healthy people do to them.
 10. Class weights against moving the line.
 11. Recall in a product search.
 12. Ads that are ranked better and earn no more.

WORDS USED IN THE CODE
  sick, healthy   what's really true
  flagged         the alarm rang for this person
  tp, fp          flagged and sick (right), flagged and healthy (a false alarm)
  fn, tn          not flagged but sick (a miss), not flagged and healthy (right)

SHORT NAMES
  ROC             Receiver Operating Characteristic: the curve of recall against the false alarm rate, for every line
  AUC             Area Under the Curve, so ROC-AUC is the area under the ROC curve
  PR-AUC          Precision-Recall, Area Under the Curve. Average precision is a common way to work it out
  F1              just a name. One score made from precision and recall

Try changing the settings below one at a time. Guess what will happen first, then run it.
"""
import numpy as np

# ---------- Settings to play with ----------
SICK_AT = (1, 3, 5, 16)          # where the sick people are on the board. Try (1, 2, 3, 4), then (1, 3, 5, 60).
LINES = (0, 1, 6, 16, 100)       # how many scans get called back. These five are the ones in the video.
MISS_COSTS = 20                  # step 8 and 10: the price of one missed tumor...
ALARM_COSTS = 1                  # ...and of one false alarm. Try 3 and 1.

PEOPLE = 100
SICK = np.isin(np.arange(1, PEOPLE + 1), SICK_AT)          # one True or False for each scan, most suspicious first


def count(sick, flagged):
    """The four counts. Every score in this file starts from them."""
    sick, flagged = np.asarray(sick, bool), np.asarray(flagged, bool)
    return (sick & flagged).sum(), (~sick & flagged).sum(), (sick & ~flagged).sum(), (~sick & ~flagged).sum()


def share(top, bottom):
    """top / bottom, or nan ("no answer") when we'd be dividing by zero."""
    return top / bottom if bottom else float("nan")


def precision(tp, fp, fn, tn):
    return share(tp, tp + fp)            # out of everyone we flagged, how many are sick?


def recall(tp, fp, fn, tn):
    return share(tp, tp + fn)            # out of everyone who's sick, how many did we flag?


def accuracy(tp, fp, fn, tn):
    return (tp + tn) / (tp + fp + fn + tn)


def f_beta(tp, fp, fn, tn, beta=1):
    """beta = 1 is F1. With beta = 2, recall counts more. With beta = 0.5, precision counts more."""
    # This is 2 x precision x recall / (precision + recall), written with the counts. It works when precision is 0 / 0 too.
    b = beta ** 2
    return share((1 + b) * tp, (1 + b) * tp + b * fn + fp)


def line_at(k):
    """The four counts when the k most suspicious scans get called back."""
    return count(SICK, np.arange(PEOPLE) < k)


def show(x, digits=0):
    return "none" if np.isnan(x) else f"{100 * x:.{digits}f}%"


def pairs_won(sick, score):
    """ROC-AUC: take one sick and one healthy person. How often does the sick one get the higher score? A tie is half a win."""
    order = np.unique(score, return_inverse=True)[1]
    sick = np.asarray(sick, bool)
    healthy_here = np.bincount(order[~sick], minlength=order.max() + 1)
    lower = np.cumsum(healthy_here) - healthy_here
    return (lower + healthy_here / 2)[order[sick]].mean() / (~sick).sum()


def average_precision(sick_in_order):
    """Walk down the list. Each time we meet a sick person, write down the precision so far. Then take the average."""
    sick = np.asarray(sick_in_order, bool)
    so_far = np.cumsum(sick) / np.arange(1, len(sick) + 1)
    return so_far[sick].mean()


def logistic(X, y, weight=1.0, rounds=30):
    """Logistic regression from Day 2. 'weight' is how much each sick row counts, compared with a healthy one."""
    A = np.column_stack([np.ones(len(X)), X])
    w, r = np.zeros(A.shape[1]), np.where(y, weight, 1.0)
    for _ in range(rounds):                                # Newton's method: the same lowest point, in far fewer steps
        p = 1 / (1 + np.exp(-A @ w))
        w += np.linalg.solve((A * (r * p * (1 - p))[:, None]).T @ A, A.T @ (r * (y - p)))
    return w


def main():
    # ========== PART 1 VIDEO: PRECISION, RECALL AND F1 (steps 1 to 7) ==========

    # STEP 1. The unplugged detector says "you're fine" to everyone. Ours rings for the 6 most suspicious scans.
    # Look for: the same accuracy. The 3 tumors we catch are cancelled out by 3 false alarms.
    print("1. THE UNPLUGGED DETECTOR")
    for name, k in (("unplugged", 0), ("our model", 6)):
        tp, fp, fn, tn = line_at(k)
        print(f"   {name}: {tp} caught + {tn} cleared = {tp + tn} right, accuracy {show(accuracy(tp, fp, fn, tn))}, tumors caught {tp} of {tp + fn}")

    # STEP 2. Move the alarm line. "none" means 0 / 0: no alarm rang, so there's nothing to be right about.
    # Look for: accuracy is lower at 16 alarms than at 0, and 16 is where we finally catch everyone.
    print("2. MOVING THE LINE")
    for k in LINES:
        c = line_at(k)
        print(f"   alarms {k:3}: accuracy {show(accuracy(*c))}, recall {show(recall(*c))}, precision {show(precision(*c))}, F1 {show(f_beta(*c), 1)}")

    # STEP 3. Four ways to turn two bars into one score, in the order the video tries them.
    # Look for: which one gives a low score to the panic machine (precision 4%, recall 100%), gives 50% when both bars
    # are at 50%, and still says 100% when both bars are full? Only the last one does all three.
    print("3. ONE SCORE FROM TWO BARS")
    for p, r in ((.04, 1), (.5, .5), (1, 1), (1, .25), (.25, 1), (.5, .75)):
        print(f"   precision {show(p)}, recall {show(r)}: average {show((p + r) / 2, 1)}, multiplied {show(p * r, 1)},"
              f" doubled {show(2 * p * r, 1)}, F1 {show(2 * p * r / (p + r), 1)}")

    # STEP 4. The numbers in this one are from Chip Huyen's interview book, section 7.3. Work them out by hand first.
    # Look for: swap which class you call positive, and accuracy stays the same but F1 changes.
    print("4. A CONFUSION MATRIX FROM THE BOOK (30 and 20 in the top row, 5 and 40 below)")
    tp, fn, fp, tn = 30, 20, 5, 40
    for name, c in (("true is positive ", (tp, fp, fn, tn)), ("false is positive", (tn, fn, fp, tp))):
        print(f"   {name}: precision {show(precision(*c), 1)}, recall {show(recall(*c), 1)}, F1 {show(f_beta(*c), 1)}, accuracy {show(accuracy(*c), 1)}")

    # STEP 5. Also from the book: 99% of the rows are class A and 1% are class B.
    # Look for: "always A" gets an F1 of 0% or 99.5%. It depends on which class you call positive, so ask.
    print("5. ALWAYS THE SAME ANSWER, AND A COIN FLIP (99% class A, 1% class B)")
    rows = 1_000_000
    is_a = np.arange(rows) < rows * 0.99
    coin = np.random.default_rng(0).random(rows) < 0.5       # True means the coin says A
    for name, says_a in (("always A ", np.full(rows, True)), ("coin flip", coin)):
        print(f"   {name}: F1 {show(f_beta(*count(~is_a, ~says_a)), 1)} if B is positive, F1 {show(f_beta(*count(is_a, says_a)), 1)} if A is positive")

    # STEP 6. Three classes. Take one class at a time and call it positive, and everything else negative.
    #   macro      a plain average of the three F1 scores, so the small classes count as much as the big one
    #   weighted   the same average, but every class counts by how many people it has
    #   micro      add up all the hits and mistakes first. With one answer per person this is just accuracy again
    # Look for: micro and weighted both say about 90%, and we miss half of the tumors.
    print("6. THREE CLASSES (rows are the truth, columns are what the model said)")
    names = ("healthy", "infection", "tumor")
    box = np.array([[84, 4, 2],
                    [2, 4, 0],
                    [2, 0, 2]])
    each, size = [], box.sum(1)
    for i, name in enumerate(names):
        tp = box[i, i]
        fp, fn = box[:, i].sum() - tp, box[i].sum() - tp
        each.append(f_beta(tp, fp, fn, 0))
        print(f"   {name:9} {str(box[i]):12} F1 {show(each[-1], 1)}")
    hits, wrong = np.trace(box), box.sum() - np.trace(box)      # one wrong answer is an fp for one class and an fn for another
    print(f"   macro {show(np.mean(each), 1)}, weighted {show(np.average(each, weights=size), 1)},"
          f" micro {show(f_beta(hits, wrong, wrong, 0), 1)}, accuracy {show(hits / box.sum(), 1)}")

    # STEP 7. F1 treats a miss and a false alarm as equal mistakes. F-beta doesn't have to.
    # Look for: F0.5 likes the careful line and F3 likes the wide one. F2 sounds like it should pick 16 as well, and it doesn't.
    # The last row tries all 101 lines. The video only compared 1, 6 and 16. Out of all of them, F1 likes 5 best.
    print("7. F-BETA")
    betas = (0.5, 1, 2, 3)
    for k in (1, 6, 16):
        print(f"   alarms {k:3}: " + ", ".join(f"F{b} {show(f_beta(*line_at(k), b), 1)}" for b in betas))
    best = {b: max(range(PEOPLE + 1), key=lambda k: np.nan_to_num(f_beta(*line_at(k), b))) for b in betas}
    print("   best of all lines: " + ", ".join(f"F{b} picks {best[b]}" for b in betas))

    # ========== PART 2 VIDEO: CHOOSING THE LINE AND COMPARING MODELS (steps 8 to 12) ==========

    # STEP 8. We made these prices up. In a real clinic, the doctors would have to choose them.
    # Look for: the cheapest line catches everyone, even with 12 false alarms.
    print(f"8. A PRICE FOR EACH MISTAKE (a miss costs {MISS_COSTS}, a false alarm costs {ALARM_COSTS})")

    def cost(k):
        tp, fp, fn, tn = line_at(k)
        return MISS_COSTS * fn + ALARM_COSTS * fp

    print("   " + "cost at " + ", ".join(f"{k}: {cost(k)}" for k in LINES))
    cheapest = min(range(PEOPLE + 1), key=cost)
    print(f"   cheapest of all lines: alarms {cheapest}, cost {cost(cheapest)}")

    # STEP 9. These two scores look at every line at once, so they judge the order of the list.
    # Then 9,900 healthy people join. The model finds all of them less suspicious than anyone on the board.
    # Look for: ROC-AUC goes up to almost 100%. Average precision (the video also calls it PR-AUC)
    # doesn't move, because the top of the list is the same.
    print("9. SCORES FOR EVERY LINE AT ONCE")
    more = np.concatenate([SICK, np.zeros(9900, bool)])
    for name, people in (("100 people   ", SICK), ("10,000 people", more)):
        fpr = count(people, np.arange(len(people)) < 16)
        print(f"   {name}: ROC-AUC {show(pairs_won(people, -np.arange(len(people))), 2)}, average precision {show(average_precision(people), 1)}"
              f" | at 16 alarms: false alarm rate {show(share(fpr[1], fpr[1] + fpr[3]), 1)}, precision {show(precision(*fpr))}")

    # STEP 10. One test result x for each person. Sick people score higher on average, but the groups overlap.
    #   plain      train normally, flag when the chance is above 50%
    #   weighted   every sick row counts MISS_COSTS / ALARM_COSTS times in training, still flag above 50%
    #   moved      train normally, but flag as soon as a miss would cost more than a false alarm
    # Look for: the last two flag nearly the same people. The weights cost you something, though: the chances are now far too high.
    print("10. CLASS WEIGHTS, OR JUST MOVE THE LINE? (2% sick, new people)")
    rng = np.random.default_rng(4)

    def clinic(n):
        sick = rng.random(n) < 0.02
        return (rng.normal(size=n) + 2 * sick)[:, None], sick

    (X, y), (X_new, y_new) = clinic(50_000), clinic(50_000)
    times = MISS_COSTS / ALARM_COSTS
    for name, weight, flag_above in (("plain   ", 1, .5), ("weighted", times, .5), ("moved   ", 1, 1 / (1 + times))):
        w = logistic(X, y, weight)
        chance = 1 / (1 + np.exp(-(w[0] + X_new @ w[1:])))
        tp, fp, fn, tn = c = count(y_new, chance > flag_above)
        print(f"   {name}: flag above {show(flag_above, 1)}, recall {show(recall(*c))}, precision {show(precision(*c))},"
              f" cost {MISS_COSTS * fn + ALARM_COSTS * fp}, average chance it gives {show(chance.mean(), 1)} (true {show(y_new.mean(), 1)})")

    # STEP 11. Someone searches for "running shoes". Six products are what they want, and the shop shows five at a time.
    # The simple search counts matching words. The second one also knows some words that mean nearly the same.
    # Look for: recall goes up, and in the first five precision goes up too. With 6 good products and 5 places,
    # recall can't get above 5 out of 6 here, whatever we do.
    print("11. RECALL IN A PRODUCT SEARCH (query: running shoes, first 5 results)")
    shop = (("red running shoes", 1), ("polish for shoes", 0), ("light sneakers for jogging", 1), ("running socks", 0), ("trail trainers", 1),
            ("wedding shoes", 0), ("running shoes for women", 1), ("jogging trainers", 1), ("garden hose", 0), ("marathon sneakers", 1))
    alike = {"running": {"running", "jogging", "marathon", "trail"}, "shoes": {"shoes", "sneakers", "trainers"}}
    wanted = sum(good for _, good in shop)
    for name, words in (("same words only ", {q: {q} for q in alike}), ("similar words too", alike)):
        # one point for each word of the query that the title covers. No points, no result.
        points = [sum(bool(group & set(title.split())) for group in words.values()) for title, _ in shop]
        top = [i for i in sorted(range(len(shop)), key=lambda i: -points[i]) if points[i]][:5]
        found = sum(shop[i][1] for i in top)
        print(f"   {name}: found {found} of {wanted}, recall@5 {show(found / wanted)}, precision@5 {show(found / len(top))}")

    # STEP 12. An ad costs 5 cents to show and a click earns 1 dollar, so we show it when the model's chance is above 5%.
    # The new model knows more, so its order is better. But it says every chance is higher than it really is.
    # We picked the size of that mistake on purpose, so that it eats up the whole gain. It won't always cancel out like this.
    # Look for: AUC goes up and the money doesn't. Then we fix the chances without touching the order, and the money goes up.
    print("12. A BETTER ORDER, THE SAME MONEY (200,000 ads)")
    r = np.random.default_rng(12)
    known, extra, never = r.normal(size=(3, 200_000)) * np.array([[1.0], [0.42], [0.6]])
    clicks = r.random(200_000) < 1 / (1 + np.exp(-(-3.4 + known + extra + never)))
    old_half = np.arange(200_000) < 100_000                 # earlier ads, with known clicks, to learn from
    new_half = ~old_half

    def model(*columns):
        F = np.column_stack(columns)
        w = logistic(F[old_half], clicks[old_half])
        return w[0] + F @ w[1:]

    def as_chance(z):
        return 1 / (1 + np.exp(-z))

    old, new = model(known), model(known, extra)
    too_high = new + 0.62
    fix = logistic(too_high[old_half][:, None], clicks[old_half])         # learn how to pull the chances back
    for name, z in (("old model        ", old), ("new model        ", too_high), ("new model, fixed ", fix[0] + fix[1] * too_high)):
        chance, clicked = as_chance(z)[new_half], clicks[new_half]
        shown = chance > 0.05
        money = clicked[shown].sum() - 0.05 * shown.sum()
        print(f"   {name}: AUC {show(pairs_won(clicked, chance), 1)}, average chance {show(chance.mean(), 1)} (true {show(clicked.mean(), 1)}),"
              f" ads shown {shown.sum()}, money ${money:.0f}")


if __name__ == "__main__":
    main()
