import csv
import hashlib
import os

BASE = r"<PROJECT_ROOT>\causalfinal"
SEED1 = {
    "grok":     os.path.join(BASE, "AllQuery", "modeloutputs", "grokresults"),
    "veo":      os.path.join(BASE, "AllQuery", "modeloutputs", "veoresults"),
    "seedance": os.path.join(BASE, "AllQuery", "modeloutputs", "seedanceresults"),
}
MULTI = os.path.join(BASE, "rebuttal_multiseed")
HERE = os.path.dirname(os.path.abspath(__file__))

def sha256(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def main():
    rows = []
    summary = []
    for model, seed1_root in SEED1.items():
        seed2_root = os.path.join(MULTI, model, "seed2")
        seed3_root = os.path.join(MULTI, model, "seed3")
        n = n_all3 = n_12 = n_13 = n_23 = n_missing = 0
        for dirpath, _, files in os.walk(seed2_root):
            for f in files:
                if not f.endswith(".mp4"):
                    continue
                rel = os.path.relpath(os.path.join(dirpath, f), seed2_root)
                p1 = os.path.join(seed1_root, rel)
                p2 = os.path.join(dirpath, f)
                p3 = os.path.join(seed3_root, rel)
                if not (os.path.exists(p1) and os.path.exists(p3)):
                    n_missing += 1
                    continue
                h1, h2, h3 = sha256(p1), sha256(p2), sha256(p3)
                same12, same13, same23 = h1 == h2, h1 == h3, h2 == h3
                n += 1
                n_12 += same12
                n_13 += same13
                n_23 += same23
                n_all3 += (same12 and same13)
                rows.append([model, rel.replace(os.sep, "/"), h1, h2, h3,
                             int(same12), int(same13), int(same23)])
        summary.append((model, n, n_missing, n_12, n_13, n_23, n_all3))
        print(f"{model}: compared={n} missing_counterpart={n_missing} "
              f"identical s1==s2:{n_12} s1==s3:{n_13} s2==s3:{n_23}")

    with open(os.path.join(HERE, "seed_hash_report.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "relpath", "sha256_seed1", "sha256_seed2", "sha256_seed3",
                    "identical_s1_s2", "identical_s1_s3", "identical_s2_s3"])
        w.writerows(rows)

    with open(os.path.join(HERE, "seed_hash_summary.md"), "w", encoding="utf-8") as f:
        f.write("# Seed resubmission SHA-256 verification\n\n")
        f.write("Same {prompt, initial image} inputs resubmitted as seed2/seed3; a fresh\n")
        f.write("generation must differ byte-wise from the other seeds.\n\n")
        f.write("| Model | Videos compared (all 3 seeds present) | Missing counterpart | s1==s2 | s1==s3 | s2==s3 |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for m, n, miss, a, b, c, _ in summary:
            f.write(f"| {m} | {n} | {miss} | {a} | {b} | {c} |\n")
        total_same = sum(a + b + c for _, _, _, a, b, c, _ in summary)
        f.write(f"\nIdentical-hash incidents across all comparisons: **{total_same}**.\n")
        f.write("Zero means every resubmission returned a genuinely new video.\n")

if __name__ == "__main__":
    main()
