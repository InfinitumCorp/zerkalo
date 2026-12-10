import contextlib, io, random, sys, traceback, copy, shutil
from pathlib import Path
import yaml
sys.path.insert(0, ".")
from zerkalo.cli import main
base = yaml.safe_load(open("examples/weekend-pedestrian/scenario.yaml", encoding="utf-8"))
base["n_agents"] = 40; base["n_llm_agents"] = 4; base["rounds"] = 3
WEIRD = [None, "", " ", "x", "\ud83d", "日本語", 0, -1, 1, 2**70, -2**70, 0.5, -0.0, 1e308, True, False, [], {}, [1], ["a"], {"a": 1}, [None], [{}], "1", "0.5", "null", "a"*5000, "../../etc", "C:\\x", ".", "seed"]
def mutate(d, rng):
    d = copy.deepcopy(d)
    for _ in range(rng.randint(1, 3)):
        path = []
        cur = d
        while True:
            if isinstance(cur, dict) and cur:
                k = rng.choice(list(cur)); path.append(k)
                if rng.random() < 0.5 or not isinstance(cur[k], (dict, list)) or not cur[k]:
                    cur[k] = rng.choice(WEIRD) if rng.random() < .85 else rng.choice(WEIRD) and None
                    break
                cur = cur[k]
            elif isinstance(cur, list) and cur:
                i = rng.randrange(len(cur))
                if rng.random() < 0.5 or not isinstance(cur[i], (dict, list)) or not cur[i]:
                    cur[i] = rng.choice(WEIRD); break
                cur = cur[i]
            else:
                break
    if isinstance(d.get("n_agents"), int) and not isinstance(d["n_agents"], bool) and d["n_agents"] > 300: d["n_agents"] = 300
    if isinstance(d.get("n_llm_agents"), int) and not isinstance(d["n_llm_agents"], bool) and d["n_llm_agents"] > 30: d["n_llm_agents"] = 30
    if isinstance(d.get("rounds"), int) and not isinstance(d["rounds"], bool) and d["rounds"] > 5: d["rounds"] = 5
    return d
rng = random.Random(int(sys.argv[1]))
root = Path(".tmp_fuzz/w"); 
fails = 0
for it in range(int(sys.argv[2])):
    shutil.rmtree(root, ignore_errors=True); (root/"seed").mkdir(parents=True)
    (root/"seed"/"brief.md").write_text("brief", encoding="utf-8")
    d = mutate(base, rng)
    try:
        txt = yaml.safe_dump(d, allow_unicode=True)
    except Exception:
        continue
    try:
        (root/"scenario.yaml").write_text(txt, encoding="utf-8", errors="surrogatepass")
    except Exception:
        continue
    cmd = rng.choice(["run", "compare"])
    err = io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = main([cmd, str(root/"scenario.yaml"), "--mock", "--out", str(root/"out")] + (["--report"] if cmd=="compare" else []))
    except SystemExit as e:
        rc = e.code
    except BaseException:
        fails += 1
        print("=== CRASH", it, cmd); print(txt[:1500]); traceback.print_exc(limit=6); continue
    if rc not in (0, 1, 2) or "Traceback" in err.getvalue():
        fails += 1; print("=== RC", rc, it, err.getvalue()[:500])
print("fails", fails)
