#!/bin/bash
# Print the held-out metrics of every recon job output (chtc/recon.sub) in recon_runs/. Run on the submit node:
#   bash chtc/check_recon.sh
for f in recon_runs/*.tar; do
  echo "== $f"
  tar -xOf "$f" --wildcards '*/recon.json' | python3 -c '
import json, sys
r = json.load(sys.stdin)
print("  gaussians", r["num_gaussians"], " seconds", r["seconds"])
for g, m in r["heldout"].items():
    print("  %-12s psnr %.2f  min %.2f  ssim %.3f  floater_px %d" % (g, m["psnr"], m["min_psnr"], m["ssim"], m["floater_px"]))
'
done
