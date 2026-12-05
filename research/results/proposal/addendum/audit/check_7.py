"""Check 7: frozen code/inputs unchanged since 7c20041 (own hashing + git), and the run.json raw-hash puzzle."""
import hashlib
import json
import subprocess

from audit_common import ADD, ROOT, PROTO, sha_lf, sha_raw

TOP = ROOT.parent


def git(*a, text=True):
    return subprocess.run(["git", "--no-optional-locks", *a], cwd=TOP, capture_output=True, text=text, check=True).stdout


code = PROTO["code_sha256"]
files = [f"research/{f}" for f in code]
print("git log 7c20041..HEAD on frozen code files:", repr(git("log", "--oneline", "7c20041..HEAD", "--", *files).strip()))
print("git diff --stat 7c20041 (commit vs working tree) on frozen code files:", repr(git("diff", "--stat", "7c20041", "--", *files).strip()))
print("git status --porcelain on frozen code files:", repr(git("status", "--porcelain", "--", *files).strip()))
bad_wt, bad_blob = [], []
for f, h in code.items():
    if sha_lf(ROOT / f) != h:
        bad_wt.append(f)
    blob = git("show", f"7c20041:research/{f}", text=False)
    if hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest() != h:
        bad_blob.append(f)
print(f"code files: {len(code)}; working tree LF-hash != protocol: {bad_wt}; blob@7c20041 LF-hash != protocol: {bad_blob}")

inputs = PROTO["input_sha256"]
bad_in = [f for f, h in inputs.items() if sha_lf(ROOT / f) != h]
in_files = [f"research/{f}" for f in inputs]
print(f"input files: {len(inputs)}; working tree hash != protocol: {bad_in}")
print("git log 7c20041..HEAD on frozen input files:", repr(git("log", "--oneline", "7c20041..HEAD", "--", *in_files).strip()))
print("git diff --stat 7c20041 on frozen input files:", repr(git("diff", "--stat", "7c20041", "--", *in_files).strip()))

# run.json records raw (not LF-normalised) hashes; explain any differences from the protocol's LF hashes
run = json.loads((ADD / "runs/F-w50/1454644/run.json").read_text())
src = {k.replace("\\", "/"): v for k, v in run["source_sha256"].items()}
print("\nrun.json raw source hashes vs protocol LF hashes (frozen code files):")
for f, h in code.items():
    r = src.get(f)
    if r is None:
        print(f"  {f}: not recorded in run.json")
        continue
    raw_now, has_crlf = sha_raw(ROOT / f), b"\r\n" in (ROOT / f).read_bytes()
    if r != h:
        print(f"  {f}: run.json {r[:10]} protocol {h[:10]} | raw now {raw_now[:10]} (== run.json: {raw_now == r}) "
              f"CRLF in working tree: {has_crlf}")
