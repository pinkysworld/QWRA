"""
CLI to run a single experiment and write CSV outputs.
Example:
  python run_experiment.py --scenario S2 --policy qwra --N 64 --T 3600 --svc-mean 3.0 \
    --beta 0.1 --lam 1.0 --mu 1.0 --seed 123 --outdir ../data/run_S2_qwra
"""
from __future__ import annotations
import argparse, os, csv, json
import numpy as np
from pathlib import Path
from simulator import ClusterSim
from workloads import scenario_arrivals
from grid import flow_traced_intensity, marginal_intensity, normalize_g_per_kwh

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", help="S1, S2, S3, or S4", required=True)
    parser.add_argument("--policy", help="one of qwra, largest_wait, round_robin", required=True)
    parser.add_argument("--N", help="number of servers", type=int, required=True)
    parser.add_argument("--T", help="duration of simulation in seconds", type=int, required=True)
    parser.add_argument("--svc-mean", help="mean service time in seconds", type=float, required=True)
    parser.add_argument("--base-rate", help="baseline request rate", type=float, default=1.0)
    parser.add_argument("--beta", help="QWRA beta parameter", type=float, default=0.1)
    parser.add_argument("--lam", help="QWRA lambda parameter", type=float, default=1.0)
    parser.add_argument("--mu", help="QWRA mu parameter", type=float, default=1.0)
    parser.add_argument("--dt", help="granularity of simulation", type=int, default=60)
    parser.add_argument("--seed", help="random seed", type=int, default=123)
    parser.add_argument("--outdir", help="directory to write output files", required=True)
    args = parser.parse_args()

    # create output directory
    outdir = Path(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    # set up simulation
    A = np.ones((args.N, args.N))
    caps = np.ones(args.N)
    sim = ClusterSim(A=A, caps=caps)
    lam = scenario_arrivals(scenario=args.scenario, T=args.T, dt=args.dt, base_rate=args.base_rate, seed=args.seed)
    flow = flow_traced_intensity(T=args.T, dt=args.dt, seed=args.seed)
    marg = marginal_intensity(flow, negate_corr=True, seed=args.seed+1)

    # run event-accurate simulation
    res = sim.run_with_jobs(T=args.T, dt=args.dt, arrivals_per_s=lam, svc_mean=args.svc_mean,
                            policy=args.policy, lam=args.lam, mu=args.mu, beta=args.beta,
                            flow_intensity_g_per_kwh=flow)

    # write summary.csv
    with open(outdir/"summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenario","policy","N","T","svc_mean","base_rate","p99","p95","mean_lat","it_kWh","facility_kWh","CO2_flow_kg"])
        w.writerow([args.scenario, args.policy, args.N, args.T, args.svc_mean, args.base_rate,
                    round(res["p99"],3), round(res["p95"],3), round(res["mean_lat"],3),
                    round(res["it_kwh"],3), round(res["facility_kwh"],3), round(res["flow_co2_kg"],3)])

    # write per_job.csv
    with open(outdir/"per_job.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["arrival","start","finish","server"])
        for j in res["jobs"]:
            if j["finish"] is not None:
                w.writerow([round(j["arrival"],3), round(j["start"],3), round(j["finish"],3), j["server"]])

    # write signals.csv
    with open(outdir/"signals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["t","arrivals_per_s","flow_g_per_kWh","marginal_g_per_kWh"])
        for k in range(int(args.T/args.dt)):
            w.writerow([k*args.dt, lam[k], flow[k], marg[k]])

    # write config.json
    cfg = vars(args); cfg["seed"]=args.seed
    with open(outdir/"config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print("Wrote outputs to", outdir)

if __name__ == "__main__":
    main()
