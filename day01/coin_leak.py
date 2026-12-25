"""Day 1 lab: get a brilliant score on coin flips, then find out why it is fake.

5,000 people each guess 100 coin flips by flipping a coin of their own. Nobody knows anything, so the honest
score is 50%. In machine learning words: a flip is a row, a person is a column (a feature), heads/tails is the answer.
Needs only NumPy. Takes a few seconds:  python coin_leak.py
"""
import numpy as np

FLIPS, TEST, PEOPLE, TEAM = 100, 20, 5000, 25
TRAIN = FLIPS - TEST


def world(rng, flips=FLIPS, people=PEOPLE):
    """Real flips, and everybody's guesses. 1 = heads, 0 = tails."""
    return rng.integers(0, 2, flips, dtype=np.int8), rng.integers(0, 2, (flips, people), dtype=np.int8)


def best_team(guesses, flips, size=TEAM):
    right = (guesses == flips[:, None]).sum(0)
    return np.argsort(-right, kind="stable")[:size]


def vote(guesses, team):
    return (guesses[:, team].mean(1) > 0.5).astype(np.int8)   # odd team, so never a tie


def score(pred, flips):
    return (pred == flips).mean()


def nearest(train_x, train_y, test_x):
    """Find the most similar row we have already seen, and copy its answer."""
    a, b = train_x.astype(np.float32) * 2 - 1, test_x.astype(np.float32) * 2 - 1
    return train_y[(b @ a.T).argmax(1)]


def one_world(rng):
    y, g = world(rng)
    tr, te = slice(0, TRAIN), slice(TRAIN, None)
    out = {}
    # 1. Wrong: choose the team using all 100 flips, then "test" on the last 20.
    leaky = best_team(g, y)
    out["leaky: team chosen on all 100"] = score(vote(g[te], leaky), y[te])
    out["  same team, 20 brand new flips"] = score(vote(rng.integers(0, 2, (TEST, PEOPLE), dtype=np.int8), leaky), rng.integers(0, 2, TEST))
    # 2. Right: choose the team on the first 80 only.
    clean = best_team(g[tr], y[tr])
    out["clean: team chosen on first 80"] = score(vote(g[te], clean), y[te])
    # 3. Alarm: scramble the answers, rerun everything. A pipeline with no leak must fall to 50%.
    s = rng.permutation(y)
    out["shuffled answers, leaky steps"] = score(vote(g[te], best_team(g, s)), s[te])
    out["shuffled answers, clean steps"] = score(vote(g[te], best_team(g[tr], s[tr])), s[te])
    # 4. One best person picked on 20 flips (validation), then checked on 20 others (test).
    v, t = slice(60, 80), slice(80, 100)
    star = best_team(g[v], y[v], 1)
    out["best of 5,000 on the 20 used to pick"] = score(g[v][:, star[0]], y[v])
    out["  the same person on 20 others"] = score(g[t][:, star[0]], y[t])
    # 5. Every row copied once, then shuffled and split. The model copies the most similar row.
    few = g[:, :50]
    x2, y2 = np.repeat(few, 2, 0), np.repeat(y, 2)
    p = rng.permutation(200)
    out["rows copied BEFORE the split"] = score(nearest(x2[p[:160]], y2[p[:160]], x2[p[160:]]), y2[p[160:]])
    p = rng.permutation(100)
    a, b = p[:80], p[80:]
    base = score(nearest(few[a], y[a], few[b]), y[b])
    out["no copies"] = base
    out["copies inside training only"] = score(nearest(np.repeat(few[a], 2, 0), np.repeat(y[a], 2), few[b]), y[b])
    out["copies inside test only"] = score(nearest(few[a], y[a], np.repeat(few[b], 2, 0)), np.repeat(y[b], 2))
    # What the shuffle alarm catches and misses.
    s2 = np.repeat(rng.permutation(y), 2)                       # scramble first, then copy: still caught
    p = rng.permutation(200)
    out["shuffle alarm on copied rows"] = score(nearest(x2[p[:160]], s2[p[:160]], x2[p[160:]]), s2[p[160:]])
    note = y ^ (rng.random(FLIPS) < 0.05).astype(np.int8)       # a column written down AFTER the flip, 95% right
    h = g.copy(); h[:, 0] = note
    out["one column written after the flip"] = score(vote(h[te], best_team(h[tr], y[tr], 1)), y[te])
    out["  shuffle alarm on that column"] = score(vote(h[te], best_team(h[tr], s[tr], 1)), s[te])
    # 6. Tweets: 20 stories, 5 similar posts each, one coin-flip answer per story. Posts are in time order.
    story = np.repeat(np.arange(20), 5)
    base_x, ans = rng.integers(0, 2, (20, 50), dtype=np.int8), rng.integers(0, 2, 20)
    x = base_x[story] ^ (rng.random((100, 50)) < 0.1).astype(np.int8)
    yy = ans[story]
    p = rng.permutation(100)
    out["posts split at random"] = score(nearest(x[p[:80]], yy[p[:80]], x[p[80:]]), yy[p[80:]])
    out["posts split by time"] = score(nearest(x[:80], yy[:80], x[80:]), yy[80:])
    # 7. The exercise: every row copied once again, but split down the middle.
    p = rng.permutation(200)
    out["rows copied, then split in half"] = score(nearest(x2[p[:100]], y2[p[:100]], x2[p[100:]]), y2[p[100:]])
    return out


if __name__ == "__main__":
    # One room, the one in the video.
    rng = np.random.default_rng(1)
    y, g = world(rng)
    right = (g == y[:, None])
    team = best_team(g, y)
    clean = best_team(g[:TRAIN], y[:TRAIN])
    print("One room")
    print("  average person:", right.sum(0).mean().round(1), "of 100; best person:", right.sum(0).max(), "; worst:", right.sum(0).min())
    print("  leaky team on the 20 test flips:", int(round(20 * score(vote(g[TRAIN:], team), y[TRAIN:]))), "of 20")
    print("  clean team on the 20 test flips:", int(round(20 * score(vote(g[TRAIN:], clean), y[TRAIN:]))), "of 20")
    print("  leaky team, each member on those 20 flips: average", right[TRAIN:][:, team].sum(0).mean().round(1), "of 20")
    print("  people in both teams:", len(set(team) & set(clean)), "of", TEAM)

    runs = [one_world(np.random.default_rng(100 + i)) for i in range(400)]
    print("\nAverage of 400 rooms")
    for k in runs[0]:
        v = np.array([r[k] for r in runs])
        print(f"  {k:<40}{v.mean():6.1%}   (give or take {v.std() / 20:.1%})")
    p = 160 / 199
    print(f"\nCopies, worked out by hand: {p:.3f} x 1 + {1 - p:.3f} x 0.5 = {p + (1 - p) / 2:.3f}")
    p = 100 / 199
    print(f"The exercise, split in half:   {p:.3f} x 1 + {1 - p:.3f} x 0.5 = {p + (1 - p) / 2:.3f}")
