"""紧凑匹配求解器对拍：800 随机例 + 强制边可选性，与暴力枚举比较。"""
import itertools
import random
import sys

sys.path.insert(0, "/workspace")

from diffraction.compact import CompactMatchingSolver, reach_bits_from_catalog
from diffraction.feasibility import FeasibilityContext
from diffraction.types import Candidate, Selection


class Cat:
    def __init__(self, cands):
        self._c = cands

    def eligible(self):
        return self._c

    def score(self, c):
        return 1.0


def deficits(ctx):
    cc = {}
    for s in ctx.reserved:
        cc[s.category] = cc.get(s.category, 0) + 1
    return {k: max(0, ctx.category_min.get(k, 0) - cc.get(k, 0)) for k in ctx.category_min}


def brute_feasible(ctx, cands):
    free = set(ctx.free_slots)
    reserved_classes = {s.cls for s in ctx.reserved}
    reserved_slots = {s.slot for s in ctx.reserved}
    classes = {}
    for c in cands:
        if c.cls in reserved_classes:
            continue
        classes.setdefault(c.cls, []).append(c)
    need = ctx.pick - len(ctx.reserved)
    if need < 0 or len(free) < need or sum(deficits(ctx).values()) > need:
        return False
    catcount = {s.category: 0 for s in ctx.reserved}
    for s in ctx.reserved:
        catcount[s.category] = catcount.get(s.category, 0) + 1
    for sub in itertools.combinations(list(classes), min(need, len(classes))):
        if len(sub) < need:
            continue

        def assign(i, used, cats):
            if i == len(sub):
                return all(cats.get(k, 0) >= v for k, v in ctx.category_min.items())
            for c in classes[sub[i]]:
                for s in c.slots:
                    if s in free and s not in used:
                        cats[c.category] = cats.get(c.category, 0) + 1
                        if assign(i + 1, used | {s}, cats):
                            return True
                        cats[c.category] -= 1
            return False

        if assign(0, set(reserved_slots), dict(catcount)):
            return True
    return False


def one_trial(rng):
    nslots = rng.randint(3, 8)
    ncls = rng.randint(2, 7)
    pick = rng.randint(1, nslots)
    slots = [f"s{i}" for i in range(nslots)]
    cands = []
    for cl in range(ncls):
        cat = str(cl % 3)
        sup = set(rng.sample(slots, rng.randint(1, min(3, nslots))))
        cands.append(Candidate(str(cl), str(cl), cat, frozenset(sup), True, cl))
    catmin = {str(k): rng.randint(0, 2) for k in range(3)}
    cat = Cat(cands)
    nres = rng.randint(0, min(2, pick - 1))
    reserved, occ = [], set()
    for _ in range(nres):
        c = rng.choice(cands)
        avail = [x for x in c.slots if x not in occ]
        if not avail:
            break
        s = rng.choice(avail)
        occ.add(s)
        reserved.append(Selection(c.cid, c.cls, c.category, s, 1.0, True))
    reserved_classes = {s.cls for s in reserved}
    ctx = FeasibilityContext(cat, tuple(slots), catmin, pick, (), tuple(reserved), frozenset(occ))
    reach, cc = reach_bits_from_catalog(ctx, cat)
    sol = CompactMatchingSolver(ctx, reach, cc)
    if sol.feasible != brute_feasible(ctx, cands):
        return ("FEAS", sol.feasible, brute_feasible(ctx, cands), slots, catmin, pick, reserved, cands)
    if not sol.feasible:
        return None
    selectable = sol.selectable_classes()
    for cl in {c.cls for c in cands}:
        if cl in reserved_classes:
            continue
        members = [x for x in cands if x.cls == cl]
        want = False
        for s in set(members[0].slots) - set(occ):
            fctx = FeasibilityContext(
                cat, tuple(slots), catmin, pick, (),
                tuple(reserved) + (Selection(members[0].cid, cl, members[0].category, s, 1.0, True),),
                frozenset(occ) | {s},
            )
            if brute_feasible(fctx, cands):
                want = True
                break
        if (cl in selectable) != want:
            return ("SELECT", cl, cl in selectable, want, slots, catmin, pick, reserved, cands)
    return None


def main():
    rng = random.Random(2026)
    mism = 0
    for trial in range(1200):
        bad = one_trial(rng)
        if bad:
            mism += 1
            print("MISMATCH", trial, bad[:4])
            if mism >= 5:
                break
    print("1200 trials, mismatches:", mism)


if __name__ == "__main__":
    main()
