# usage: run_mv.py <views_dir> <out.glb> [resolution]
import os, sys, time, json
VD, OUT = sys.argv[1], sys.argv[2]; RES = int(sys.argv[3]) if len(sys.argv) > 3 else 1536
os.environ["TORCH_HOME"] = os.environ["PIXAL3D_TORCH_HOME"]
os.chdir(os.environ["PIXAL3D_REPO"]); sys.path.insert(0, os.environ["PIXAL3D_REPO"])
import torch
import inference_mv as inf
D3 = os.environ["PIXAL3D_DINOV3"]
for c in inf.IMAGE_COND_CONFIGS.values(): c["model_name"] = D3
t = time.time()
inf.run_inference(views_dir=VD, output_path=OUT, model_path=os.environ["PIXAL3D_WEIGHTS"],
                  config_file="pipeline_mv.json", low_vram=True, resolution=RES, num_views=(int(os.environ["PX_NV"]) if os.environ.get("PX_NV") else None), seed=int(os.environ.get("PX_SEED", "42")))
tot = time.time() - t
json.dump({"total_s": tot, "maxalloc_mib": torch.cuda.max_memory_allocated()/2**20, "resolution": RES, "seed": int(os.environ.get("PX_SEED", "42")),
           "low_vram": True}, open(OUT + ".run.json", "w"), indent=1)
print(f"[total] {tot:.1f}s maxalloc={torch.cuda.max_memory_allocated()/2**20:.0f}MiB")
