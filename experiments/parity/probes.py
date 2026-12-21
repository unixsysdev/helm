"""Generate held-out table grammars. Only visible cells are probed."""

import json
import random

from programs import HERE, W


def gen():
    rng = random.Random(2367021)

    def perm():
        return rng.sample(range(5), 5)

    def func(latin):
        while True:
            if latin:
                a, b, c = perm(), perm(), perm()
                table = [[c[(a[x] + b[y]) % 5] for y in range(5)] for x in range(5)]
                # Exclude affine functions of the two arguments in this coding.
                p = (table[1][0] - table[0][0]) % 5
                q = (table[0][1] - table[0][0]) % 5
                if all(
                    table[i][j] == (p * i + q * j + table[0][0]) % 5
                    for i in range(5)
                    for j in range(5)
                ):
                    continue
            else:
                table = [perm() for _ in range(5)]
                if all(len(set(col)) == 5 for col in zip(*table)):
                    continue
            return table

    meta = []
    prompts = []
    seen = set()
    for j in range(32):
        tab = func(j < 16)
        assert str(tab) not in seen
        seen.add(str(tab))
        visible = sorted(rng.sample(range(25), 20))
        meta.append(dict(table=tab, visible=visible))
        literal = (
            "("
            + ",".join("(" + ",".join(str(v) for v in row) + ")" for row in tab)
            + ")"
        )
        for i in visible:
            x, y = divmod(i, 5)
            src = f"def h(p,q): return {literal}[p][q]\nprint(h({x},{y}))\n# Output: "
            ans = []
            exec(src, {"__builtins__": dict(print=ans.append)})
            assert ans == [tab[x][y]]
            prompts.append(src)
    (HERE / "probes.json").write_text(json.dumps(meta))
    with (W / "probes.txt").open("w") as f:
        for i, s in enumerate(prompts):
            print(i, len(s), file=f)
            print(s, file=f)
    print(len(prompts), "held-out function probes")


if __name__ == "__main__":
    gen()
