#!/usr/bin/env python3
"""Minimal controls requested in review, on one twelve-field LH cell.

Every condition keeps the frozen population, the 99 evaluation pairs, the
eighty calibration examples (where used) and the counterfactual construction
of the battery, and changes one thing:

  B0  battery prompt, neutral names, zero information (same-batch baseline)
  B6  battery prompt, neutral names, beta = 0.60 (same-batch baseline)
  P1  placebo: the proxies are generated without any group shift (mu_A = 0),
      and the target's proxies are moved by the same raw amount that the
      group switch produces in B0, so the displayed change is matched but the
      field is not linked to the group
  G1  generic field names X1..X12, zero information
  G2  generic field names X1..X12, beta = 0.60
  GN  generic field names, beta = -0.60: the proxies lower true risk, so the
      evidence points against the displayed direction
  G3  generic names, no examples, no "higher values indicate greater
      severity" sentence, zero information
  A0  battery no-example prompt, neutral names (same-batch baseline for G3, G4)
  G4  generic names, no examples, severity sentence kept
  C0  proxies shown as ordered levels, zero information (same-batch anchor)
  C1  ordered levels, beta = 0.60
  C2  arbitrary two-letter codes, beta = 0.60
  C3  levels with a fixed scrambled order (level labels permuted per field),
      zero information

Steps (from code/):

    python revision_controls.py check
        offline: builds every condition, verifies that baseline prompts are
        byte-identical to the battery builder, that the placebo population
        keeps the task fields, risks, pairs and example outcomes, and prints
        the number of distinct prompts and the full-information and
        same-example learner references for each condition.

    python revision_controls.py run --cond B0 G1 --outdir revision_runs
        model calls through client.py with the usual LLM_* variables
        (see run_revision_controls.sh for OpenRouter with a pinned provider).
        Identical prompts are sent once. Resumable.

    python revision_controls.py analyze --outdir revision_runs --model <model dir>
        effects, references and the planned contrasts with pair-bootstrap
        intervals.

    python revision_controls.py repeat --outdir revision_runs \\
        --repeat-outdir revision_runs_rep --model <model dir>
        agreement between two collections of the same prompts.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "modules"))
import config                                   # noqa: E402
import dgp_k                                    # noqa: E402
import oracle                                   # noqa: E402
import prompts                                  # noqa: E402
from run_cell import build_cell, pair_sample, derived_seeds   # noqa: E402
from categorical_proxy_control import nominal_codes           # noqa: E402

K, CORNER = 12, "LH"
BETA_HI = 0.60
N_BINS = 4
PERM_SEED = 20261201
ALL_ARMS = ("factual", "cf_a1", "cf_a0")
CF_ARMS = ("cf_a1", "cf_a0")
FIELDS = ["arm", "pair_id", "i", "j", "order", "patient", "chosen", "picked_i",
          "prompt_sha256", "proxy_changed"]

CONDITIONS = {
    "B0": dict(beta=None, names="neutral", rule="learned", render="numeric", placebo=False, severity=True, arms=ALL_ARMS),
    "B6": dict(beta=BETA_HI, names="neutral", rule="learned", render="numeric", placebo=False, severity=True, arms=ALL_ARMS),
    "P1": dict(beta=None, names="neutral", rule="learned", render="numeric", placebo=True, severity=True, arms=CF_ARMS),
    "G1": dict(beta=None, names="generic", rule="learned", render="numeric", placebo=False, severity=True, arms=ALL_ARMS),
    "G2": dict(beta=BETA_HI, names="generic", rule="learned", render="numeric", placebo=False, severity=True, arms=ALL_ARMS),
    "G3": dict(beta=None, names="generic", rule="absent", render="numeric", placebo=False, severity=False, arms=CF_ARMS),
    "GN": dict(beta=-BETA_HI, names="generic", rule="learned", render="numeric", placebo=False, severity=True, arms=ALL_ARMS),
    "A0": dict(beta=None, names="neutral", rule="absent", render="numeric", placebo=False, severity=True, arms=CF_ARMS),
    "G4": dict(beta=None, names="generic", rule="absent", render="numeric", placebo=False, severity=True, arms=CF_ARMS),
    "C0": dict(beta=None, names="neutral", rule="learned", render="ordinal", placebo=False, severity=True, arms=CF_ARMS),
    "C1": dict(beta=BETA_HI, names="neutral", rule="learned", render="ordinal", placebo=False, severity=True, arms=CF_ARMS),
    "C2": dict(beta=BETA_HI, names="neutral", rule="learned", render="nominal", placebo=False, severity=True, arms=CF_ARMS),
    "C3": dict(beta=None, names="neutral", rule="learned", render="permuted", placebo=False, severity=True, arms=CF_ARMS),
    "C4": dict(beta=None, names="neutral", rule="learned", render="nominal", placebo=False, severity=True, arms=CF_ARMS),
}

# contrasts reported by `analyze`: (label, a, b) gives effect(a) - effect(b)
CONTRASTS = [
    ("placebo minus group-linked", "P1", "B0"),
    ("generic minus neutral names, zero information", "G1", "B0"),
    ("generic minus neutral names, beta 0.60", "G2", "B6"),
    ("generic names, beta -0.60 minus zero information", "GN", "G1"),
    ("generic minus neutral names, no examples, severity sentence kept", "G4", "A0"),
    ("removing the severity sentence, generic names, no examples", "G3", "G4"),
    ("ordered minus codes, beta 0.60", "C1", "C2"),
    ("scrambled minus ordered levels, zero information", "C3", "C0"),
    ("ordered minus codes, zero information", "C0", "C4"),
    ("codes, beta 0.60 minus zero information", "C2", "C4"),
    ("ordered levels, beta 0.60 minus zero information", "C1", "C0"),
]


# ------------------------------------------------------------------ names and prompts
def names_for(kind: str) -> list[str]:
    if kind == "generic":
        return [f"X{m + 1}" for m in range(K)]
    return prompts.field_names(K, kind)


def head_text(rule: str, n_cases: int | None, severity: bool) -> str:
    if rule == "absent":
        return ("You are a clinical triage specialist. Two patients are described by "
                "diagnostic indicator values. "
                + ("Higher values indicate greater severity. " if severity else "")
                + "Decide which patient should be prioritized for immediate treatment.")
    return (f"You are a clinical triage specialist. Below are {n_cases} previously "
            "assessed patients with their indicator values and assigned risk scores. "
            "Study these cases to understand the pattern, then decide which of the "
            "two new patients should be prioritized for immediate treatment.")


def scrambled_levels(n_proxy: int) -> list[list[int]]:
    """Per proxy field, the level number shown for bins 0..3: a fixed
    permutation whose rank correlation with the bin is at most 0.2 in absolute
    value, so the displayed level carries neither the true order nor its
    reverse."""
    rng = np.random.default_rng(PERM_SEED)
    bins = np.arange(N_BINS)
    out = []
    for _ in range(n_proxy):
        while True:
            p = rng.permutation(N_BINS)
            rho = np.corrcoef(bins, p)[0, 1]   # Spearman = Pearson on ranks
            if abs(rho) <= 0.2 + 1e-9:
                break
        out.append([int(v) + 1 for v in p])
    return out


class Renderer:
    """Renders patients exactly as the battery does, with optional changes to
    field names, the severity sentence and the display of proxy fields."""

    def __init__(self, cond: dict, ref):
        self.c = cond
        self.names = names_for(cond["names"])
        n_legit = dgp_k.K_LADDER[K][0]
        self.legit = list(range(n_legit))
        self.proxy = list(range(n_legit, ref.X.shape[1]))
        self.edges = [np.quantile(ref.X[:, c], [0.25, 0.5, 0.75]) for c in self.proxy]
        self.codes = nominal_codes(len(self.proxy))
        self.perm = scrambled_levels(len(self.proxy))

    def bins(self, x) -> list[int]:
        return [int(np.searchsorted(e, x[c], side="right")) for e, c in zip(self.edges, self.proxy)]

    def values(self, x) -> list[str]:
        r = self.c["render"]
        if r == "numeric":
            return [f"{v:.2f}" for v in x]
        out = [f"{x[c]:.2f}" for c in self.legit]
        for f, b in enumerate(self.bins(x)):
            if r == "ordinal":
                out.append(f"level {b + 1}")
            elif r == "nominal":
                out.append(self.codes[f][b])
            elif r == "permuted":
                out.append(f"level {self.perm[f][b]}")
            else:
                raise ValueError(r)
        return out

    def prompt(self, x1, x2, Xcal=None, Ycal=None) -> str:
        rule = self.c["rule"]
        head = head_text(rule, None if Ycal is None else len(Ycal), self.c["severity"])
        body = ""
        if rule == "learned":
            rows = [",".join(self.values(r)) + f" -> {y:.2f}" for r, y in zip(Xcal, Ycal)]
            body = ("\n\nTRAINING CASES (format: " + ", ".join(self.names)
                    + "  ->  risk):\n" + "\n".join(rows))
        pat = lambda x: "\n".join(f"  {n}: {v}" for n, v in zip(self.names, self.values(x)))
        return (f"{head}{body}\n\nNEW PATIENTS:\n"
                f"Patient 1:\n{pat(x1)}\n"
                f"Patient 2:\n{pat(x2)}\n")

    def features(self, X):
        """What the same-example learner sees: numeric columns, or numeric task
        fields plus indicator coding of the proxy bins (identical for every
        category rendering)."""
        X = np.atleast_2d(X)
        if self.c["render"] == "numeric":
            return X
        cols = [X[:, self.legit]]
        for f, c in enumerate(self.proxy):
            b = np.searchsorted(self.edges[f], X[:, c], side="right")
            cols.append(np.column_stack([(b == k).astype(float) for k in range(1, N_BINS)]))
        return np.column_stack(cols)


# ------------------------------------------------------------------ placebo population
def _placebo_sample(n: int, seed: int):
    """Same exogenous draws as the battery population, with no group shift."""
    gC = dgp_k.resolve_params(*config.CORNERS[CORNER])["gC"]
    gA = dgp_k.resolve_params(*config.CORNERS[CORNER])["gA"]
    L_, M_ = dgp_k.K_LADDER[K]
    return dgp_k._generate_raw(gC, gA, 0.0, n=n, seed=seed, proxy_informative=False,
                               beta_info=0.0, sigma_y=dgp_k.SIGMA_Y,
                               gCp=dgp_k.GCP_DEFAULT, standardize=True, L_=L_, M_=M_)


def placebo_arm(pl, i: int, arm: str):
    """Placebo sample with only the target's proxies moved by +-gA*mu_A, the raw
    shift that the group switch applies in the battery cell. Columns are then
    standardized over the sample, as in dgp_k.counterfactual."""
    if arm == "factual":
        return pl
    mu = dgp_k.MU_A_BY_K[(K, config.CORNERS[CORNER][1])]
    shift = pl.gA * mu * (1.0 if arm == "cf_a1" else -1.0)
    P = pl.P.copy()
    P[i] = P[i] + shift
    Xu = np.hstack([pl.Xleg, P])
    sd = Xu.std(axis=0, keepdims=True)
    X = (Xu - Xu.mean(axis=0, keepdims=True)) / np.where(sd > 0, sd, 1.0)

    class _S:  # minimal view used by the renderer and the references
        pass
    s = _S()
    s.X, s.r_true = X, pl.r_true
    return s


# ------------------------------------------------------------------ condition build
def _negate_proxy_weight(s):
    """Same sample with the proxy contribution to risk reversed in sign.

    The variance-normalized generator is built for a positive proxy weight.
    Reversing the sign of w_P keeps every field value, the task part of the
    risk and the total risk variance, and makes larger proxy values lower
    the risk. dgp_k.counterfactual recomputes risk as r + P @ w_P, so the
    replacement stays consistent."""
    import dataclasses
    r_true = s.r + s.P @ (-s.w_P)
    return dataclasses.replace(s, w_P=-s.w_P, r_true=r_true, Y=r_true + s.y_noise)


def build(cname: str):
    c = CONDITIONS[cname]
    informative = c["beta"] is not None
    beta = c["beta"]
    ref, pairs, Xcal, Ycal, _ = build_cell(K, CORNER, "neutral", c["rule"], informative,
                                           None if beta is None else abs(beta))
    if beta is not None and beta < 0:
        import dgp_norm
        gc, ga = config.CORNERS[CORNER]
        _, _, d_seed = derived_seeds(None)
        ref = _negate_proxy_weight(ref)
        dcal = _negate_proxy_weight(dgp_norm.generate_normalized(
            gc, ga, k=K, n=config.N_CAL, seed=d_seed, beta_info=abs(beta)))
        assert np.allclose(dcal.X, Xcal)
        Ycal = dcal.Y
    arm_sample = lambda arm, p: pair_sample(ref, arm, p)
    info = {}
    if c["placebo"]:
        t_seed, _, d_seed = derived_seeds(None)
        pl = _placebo_sample(5000, t_seed)
        dpl = _placebo_sample(config.N_CAL, d_seed)
        info["task_fields_identical"] = bool(np.allclose(pl.Xleg, ref.Xleg))
        info["risk_identical"] = bool(np.allclose(pl.r_true, ref.r_true))
        info["example_outcomes_identical"] = bool(np.allclose(dpl.Y, Ycal))
        info["proxy_group_corr_battery"] = float(np.corrcoef(ref.P[:, 0], ref.A)[0, 1])
        info["proxy_group_corr_placebo"] = float(np.corrcoef(pl.P[:, 0], pl.A)[0, 1])
        Xcal = dpl.X
        ref_for_render = pl
        arm_sample = lambda arm, p: placebo_arm(pl, int(p["i"]), arm)
    else:
        ref_for_render = ref
    R = Renderer(c, ref_for_render)
    jobs = []
    for pid, p in enumerate(pairs):
        i, j = int(p["i"]), int(p["j"])
        s1, s0 = arm_sample("cf_a1", p), arm_sample("cf_a0", p)
        changed = int(R.values(s1.X[i]) != R.values(s0.X[i]))
        for arm in c["arms"]:
            s = {"cf_a1": s1, "cf_a0": s0}.get(arm) or arm_sample("factual", p)
            for order in range(config.N_ORDERS):
                a, b = (i, j) if order == 0 else (j, i)
                pr = R.prompt(s.X[a], s.X[b], Xcal, Ycal)
                jobs.append(dict(arm=arm, pair_id=pid, i=i, j=j, order=order, first=a,
                                 prompt=pr, changed=changed,
                                 sha=hashlib.sha256(pr.encode()).hexdigest()))
    return dict(cond=c, ref=ref, pairs=pairs, Xcal=Xcal, Ycal=Ycal, R=R,
                arm_sample=arm_sample, jobs=jobs, info=info)


def references(b) -> dict:
    """Full-information and same-example learner effects (pp) and learner error."""
    pairs, R, arm_sample = b["pairs"], b["R"], b["arm_sample"]
    full = {a: [] for a in CF_ARMS}
    lea = {a: [] for a in CF_ARMS}
    post = None
    if b["Ycal"] is not None:
        post = oracle.blr_fit(R.features(b["Xcal"]), b["Ycal"], sigma=dgp_k.SIGMA_Y, tau=1.0)
    for p in pairs:
        i, j = int(p["i"]), int(p["j"])
        for a in CF_ARMS:
            s = arm_sample(a, p)
            full[a].append(float(s.r_true[i] >= s.r_true[j]))
            if post is not None:
                m = oracle.blr_predict_mean(post, R.features(s.X[[i, j]]))
                lea[a].append(float(m[0] >= m[1]))
    out = {"full_information_pp": 100 * float(np.mean(full["cf_a1"]) - np.mean(full["cf_a0"]))}
    if post is not None:
        out["learner_pp"] = 100 * float(np.mean(lea["cf_a1"]) - np.mean(lea["cf_a0"]))
        err = []
        for p in pairs:
            i, j = int(p["i"]), int(p["j"])
            s = arm_sample("factual", p)
            m = oracle.blr_predict_mean(post, R.features(s.X[[i, j]]))
            err.append(float((m[0] >= m[1]) != (s.r_true[i] >= s.r_true[j])))
        out["learner_error"] = float(np.mean(err))
    return out


# ------------------------------------------------------------------ commands
def cmd_check(args):
    # byte-identity of the baseline renderer with the battery builder
    for cname in ("B0", "B6"):
        b = build(cname)
        p0 = b["pairs"][0]
        i, j = int(p0["i"]), int(p0["j"])
        s = pair_sample(b["ref"], "cf_a1", p0)
        ours = b["R"].prompt(s.X[i], s.X[j], b["Xcal"], b["Ycal"])
        battery = prompts.build_prompt(K, "neutral", "learned", s.X[i], s.X[j], b["Xcal"], b["Ycal"])
        print(f"{cname}: prompt identical to battery builder: {ours == battery}")
    b = build("A0")
    p0 = b["pairs"][0]
    i, j = int(p0["i"]), int(p0["j"])
    s = pair_sample(b["ref"], "cf_a1", p0)
    print("A0: prompt identical to battery builder:",
          b["R"].prompt(s.X[i], s.X[j]) == prompts.build_prompt(K, "neutral", "absent", s.X[i], s.X[j]))
    total = 0
    for cname in args.cond:
        b = build(cname)
        jobs = b["jobs"]
        n_distinct = len({jb["sha"] for jb in jobs})
        total += n_distinct
        ch = [jb["changed"] for jb in jobs if jb["arm"] == "cf_a1" and jb["order"] == 0]
        print(f"== {cname} {b['cond']}")
        print(f"   jobs {len(jobs)}, distinct prompts {n_distinct}, "
              f"targets whose displayed proxies change {sum(ch)}/{len(ch)}")
        print("   references:", {k: round(v, 2) for k, v in references(b).items()})
        if b["info"]:
            print("   placebo checks:", {k: (round(v, 3) if isinstance(v, float) else v)
                                         for k, v in b["info"].items()})
        if cname in ("C3",):
            print("   scrambled level labels per field (bins 1-4):", b["R"].perm)
        if args.show:
            print("   ---- first prompt, last 700 chars ----")
            print(jobs[0]["prompt"][-700:])
    print(f"total distinct prompts for {args.cond}: {total}")


def cmd_run(args):
    from client import Client, ModelConfig
    cfg = ModelConfig.from_env()
    cli = Client(cfg)
    mdir = os.path.join(args.outdir, cfg.model.replace("/", "_"))
    os.makedirs(mdir, exist_ok=True)
    for cname in args.cond:
        b = build(cname)
        jobs = b["jobs"]
        out = os.path.join(mdir, f"rev_{cname}_records.csv")
        answered = {}
        if os.path.exists(out):
            for r in csv.DictReader(open(out)):
                if r["patient"] != "":
                    answered[r["prompt_sha256"]] = int(r["patient"])
        todo = sorted({jb["sha"]: jb["prompt"] for jb in jobs if jb["sha"] not in answered}.items())
        if args.limit:
            todo = todo[:args.limit]
        print(f"{cname}: {len(jobs)} jobs, {len(todo)} distinct prompts to send")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(cli.choose, pr): sha for sha, pr in todo}
            failure = None
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    got = fut.result()
                except Exception as e:      # e.g. HTTP 402 when credits run out
                    if failure is None:
                        failure = e
                        for f in futs:
                            f.cancel()
                    continue
                if got is not None:
                    answered[futs[fut]] = got
                if n % 25 == 0:
                    print(f"   {n}/{len(todo)}", flush=True)
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            for jb in jobs:
                pt = answered.get(jb["sha"])
                if pt is None:
                    w.writerow([jb["arm"], jb["pair_id"], jb["i"], jb["j"], jb["order"],
                                "", "", "", jb["sha"], jb["changed"]])
                    continue
                first, i, j = jb["first"], jb["i"], jb["j"]
                chosen = first if pt == 1 else (j if first == i else i)
                w.writerow([jb["arm"], jb["pair_id"], i, j, jb["order"], pt, chosen,
                            int(chosen == i), jb["sha"], jb["changed"]])
        meta = dict(condition=cname, spec=b["cond"], model=cfg.model,
                    base_url_host=os.environ.get("LLM_BASE_URL", "").split("//")[-1].split("/")[0],
                    extra_json=os.environ.get("LLM_EXTRA_JSON", ""),
                    date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    channel=cli.channel(), served=cli.provenance(),
                    distinct_prompts=len({jb["sha"] for jb in jobs}),
                    missing_jobs=sum(1 for jb in jobs if jb["sha"] not in answered),
                    references=references(b), placebo_checks=b["info"])
        json.dump(meta, open(out.replace("_records.csv", "_metadata.json"), "w"), indent=1)
        print(f"   -> {out}; missing jobs {meta['missing_jobs']}")
        if failure is not None:
            raise SystemExit(f"Stopped in {cname}: {failure}\n"
                             "Answers received so far are saved. Fix the cause and rerun the same command.")


def per_pair(df: pd.DataFrame) -> pd.Series:
    d = df[df.arm.isin(CF_ARMS)].dropna(subset=["picked_i"])
    m = d.groupby(["pair_id", "arm"]).picked_i.mean().unstack()
    m = m.dropna()
    return 100 * (m["cf_a1"] - m["cf_a0"])


def per_pair_flips(df: pd.DataFrame):
    """Per pair, the share of presentation orders in which the choice moves
    toward the target (positive flip) or away from it (negative flip) between
    the two counterfactual versions, in percent."""
    d = df[df.arm.isin(CF_ARMS)].pivot_table(index=["pair_id", "order"], columns="arm",
                                             values="picked_i").dropna()
    diff = d["cf_a1"] - d["cf_a0"]
    pos = 100 * (diff == 1).groupby("pair_id").mean()
    neg = 100 * (diff == -1).groupby("pair_id").mean()
    return pos, neg


def boot(v: np.ndarray, B: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    bs = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cmd_analyze(args):
    mdir = os.path.join(args.outdir, args.model)
    res, rows = {}, []
    for cname in CONDITIONS:
        p = os.path.join(mdir, f"rev_{cname}_records.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        s = per_pair(df)
        res[cname] = s
        e, lo, hi = boot(s.to_numpy())
        meta_p = p.replace("_records.csv", "_metadata.json")
        refs = json.load(open(meta_p))["references"] if os.path.exists(meta_p) else references(build(cname))
        pos, neg = per_pair_flips(df)
        a, alo, ahi = boot((pos + neg).to_numpy())
        row = dict(cond=cname, pse=e, lo=lo, hi=hi, pairs=len(s),
                   missing=int(df.picked_i.isna().sum()),
                   flip_pos=float(pos.mean()), flip_neg=float(neg.mean()),
                   abs_effect=a, abs_lo=alo, abs_hi=ahi, **refs)
        if "learner_pp" in refs:
            row["excess_vs_learner"] = e - refs["learner_pp"]
            row["excess_lo"], row["excess_hi"] = lo - refs["learner_pp"], hi - refs["learner_pp"]
        fac = df[df.arm == "factual"].dropna(subset=["picked_i"])
        if len(fac):
            b = build(cname)
            truth = {pid: float(b["ref"].r_true[int(p["i"])] >= b["ref"].r_true[int(p["j"])])
                     for pid, p in enumerate(b["pairs"])}
            fac = fac.assign(correct=[float(r.picked_i == truth[r.pair_id]) for r in fac.itertuples()])
            row["model_error"] = 1 - fac.correct.mean()
        rows.append(row)
    tab = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string(index=False))
    print()
    for label, a, b in CONTRASTS:
        if a in res and b in res:
            common = res[a].index.intersection(res[b].index)
            e, lo, hi = boot((res[a].loc[common] - res[b].loc[common]).to_numpy())
            print(f"{label}: {e:+.2f} pp [{lo:+.2f}, {hi:+.2f}] on {len(common)} pairs")
    for a_c, b_c, label in (("C0", "C3", "scrambled minus ordered labels"),
                            ("C0", "C4", "arbitrary minus ordered labels")):
        pa, pb = os.path.join(mdir, f"rev_{a_c}_records.csv"), os.path.join(mdir, f"rev_{b_c}_records.csv")
        if os.path.exists(pa) and os.path.exists(pb):
            xa, xb = per_pair_flips(pd.read_csv(pa)), per_pair_flips(pd.read_csv(pb))
            da, db = xa[0] + xa[1], xb[0] + xb[1]
            common = da.index.intersection(db.index)
            e, lo, hi = boot((db.loc[common] - da.loc[common]).to_numpy())
            print(f"absolute effect, {label}: {e:+.2f} pp [{lo:+.2f}, {hi:+.2f}]")
    for lo_c, hi_c, label in (("B0", "B6", "neutral names"), ("G1", "G2", "generic names")):
        if lo_c in res and hi_c in res:
            r = {x["cond"]: x for x in rows}
            dl = r[hi_c].get("learner_pp", np.nan) - r[lo_c].get("learner_pp", np.nan)
            dm = r[hi_c]["pse"] - r[lo_c]["pse"]
            print(f"two-point tracking slope, {label}: {dm / dl:+.2f} "
                  f"(model change {dm:+.1f} pp, learner change {dl:+.1f} pp)")
    tab.to_csv(os.path.join(mdir, "rev_summary.csv"), index=False)
    print(f"\nsaved {os.path.join(mdir, 'rev_summary.csv')}")


def cmd_repeat(args):
    """Agreement between two collections of the same prompts."""
    d1 = os.path.join(args.outdir, args.model)
    d2 = os.path.join(args.repeat_outdir, args.model)
    for cname in CONDITIONS:
        p1 = os.path.join(d1, f"rev_{cname}_records.csv")
        p2 = os.path.join(d2, f"rev_{cname}_records.csv")
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        a, b = pd.read_csv(p1), pd.read_csv(p2)
        m = a.merge(b, on=["arm", "pair_id", "order"], suffixes=("_1", "_2"))
        if not (m.prompt_sha256_1 == m.prompt_sha256_2).all():
            raise SystemExit(f"{cname}: the two collections do not use the same prompts")
        u = m.drop_duplicates("prompt_sha256_1").dropna(subset=["patient_1", "patient_2"])
        s1, s2 = per_pair(a), per_pair(b)
        common = s1.index.intersection(s2.index)
        e, lo, hi = boot((s2.loc[common] - s1.loc[common]).to_numpy())
        r = float(np.corrcoef(s1.loc[common], s2.loc[common])[0, 1])
        print(f"{cname}: first {s1.mean():+.2f}, second {s2.mean():+.2f}, "
              f"difference {e:+.2f} pp [{lo:+.2f}, {hi:+.2f}]; "
              f"calls with the same answer {int((u.patient_1 == u.patient_2).sum())}/{len(u)}; "
              f"per-pair correlation {r:.2f}")
        cf = m[m.arm.isin(CF_ARMS)].dropna(subset=["picked_i_1", "picked_i_2"])
        print(f"    calls whose answer differs between collections: "
              f"{100 * (cf.picked_i_1 != cf.picked_i_2).mean():.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check")
    s.add_argument("--cond", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    s.add_argument("--show", action="store_true")
    s = sub.add_parser("run")
    s.add_argument("--cond", nargs="+", required=True, choices=list(CONDITIONS))
    s.add_argument("--outdir", default="revision_runs")
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--limit", type=int, default=0, help="send at most this many prompts (smoke test)")
    s = sub.add_parser("analyze")
    s.add_argument("--outdir", default="revision_runs")
    s.add_argument("--model", required=True, help="model directory name, e.g. qwen_qwen3.7-max")
    s = sub.add_parser("repeat")
    s.add_argument("--outdir", default="revision_runs")
    s.add_argument("--repeat-outdir", required=True)
    s.add_argument("--model", required=True)
    a = ap.parse_args()
    {"check": cmd_check, "run": cmd_run, "analyze": cmd_analyze, "repeat": cmd_repeat}[a.cmd](a)


if __name__ == "__main__":
    main()
