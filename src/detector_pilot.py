import argparse
import pandas as pd
from .common import CFG, path, seed_all
from .models import DeepFaceClassifier

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",default="data/processed/balanced_manifest.csv")
    ap.add_argument("--fairface-detector-model",required=True)
    ap.add_argument("--sample-size",type=int,default=CFG["detector_pilot_default"])
    args=ap.parse_args()
    seed_all()
    if not 200 <= args.sample_size <= 500:
        raise SystemExit("Pilot sample size must be between 200 and 500.")
    try:
        import dlib
    except Exception as e:
        raise SystemExit(f"dlib is required for the FairFace detector pilot: {e}")
    detector_path=path(args.fairface_detector_model)
    if not detector_path.exists():
        raise SystemExit(f"Missing dlib CNN detector weights: {detector_path}")
    df=pd.read_csv(path(args.manifest))
    # Allocate a near-equal number per race group; preserve fixed seed.
    races=sorted(df.race.unique())
    base=args.sample_size//len(races)
    remainder=args.sample_size%len(races)
    samples=[]
    for i,race in enumerate(races):
        g=df[df.race==race]
        n=min(len(g),base+(1 if i<remainder else 0))
        samples.append(g.sample(n=n,random_state=CFG["seed"]+i))
    sample=pd.concat(samples).reset_index(drop=True)
    cnn=dlib.cnn_face_detection_model_v1(str(detector_path))
    from deepface import DeepFace
    records=[]
    for row in sample.itertuples(index=False):
        img=dlib.load_rgb_image(row.image_path)
        fairface_found=len(cnn(img,1))>0
        try:
            # Strict mode: an exception means detector failure.
            faces=DeepFace.extract_faces(img_path=row.image_path,
                detector_backend="opencv",enforce_detection=True,align=False)
            deepface_found=len(faces)>0
        except Exception:
            deepface_found=False
        records.append({"image_id":row.image_id,"race":row.race,
            "fairface_detector_found":fairface_found,
            "deepface_opencv_detector_found":deepface_found})
    out=pd.DataFrame(records)
    tdir=path("results/tables"); tdir.mkdir(parents=True,exist_ok=True)
    out.to_csv(tdir/"detector_pilot_image_level.csv",index=False)
    summary=[]
    for model,col in [("fairface_dlib_cnn","fairface_detector_found"),
                      ("deepface_opencv","deepface_opencv_detector_found")]:
        summary.append({"model":model,"group":"OVERALL","n":len(out),
                        "failure_rate":float((~out[col]).mean())})
        for race,g in out.groupby("race"):
            summary.append({"model":model,"group":race,"n":len(g),
                            "failure_rate":float((~g[col]).mean())})
    result=pd.DataFrame(summary)
    result.to_csv(tdir/"detector_pilot_summary.csv",index=False)
    overall_trigger=(result[result.group=="OVERALL"].failure_rate >
                     CFG["detector_overall_threshold"]).any()
    group_trigger=(result[result.group!="OVERALL"].failure_rate >
                   CFG["detector_group_threshold"]).any()
    trigger=bool(overall_trigger or group_trigger)
    decision="ADD_FULL_PIPELINE_SECONDARY_ANALYSIS" if trigger else "KEEP_CLASSIFIER_ONLY_PRIMARY_ANALYSIS"
    log=path("results/logs/detector_decision.txt"); log.parent.mkdir(parents=True,exist_ok=True)
    log.write_text(f"seed={CFG['seed']}\\nsample_size={len(out)}\\ntrigger={trigger}\\ndecision={decision}\\n"
        f"overall_threshold={CFG['detector_overall_threshold']}\\ngroup_threshold={CFG['detector_group_threshold']}\\n")
    print(result.to_string(index=False))
    print("\\nDECISION:",decision)
    if trigger:
        print("IMPORTANT: implement and validate the full detector+classifier secondary branch before claiming it was completed.")
if __name__=="__main__": main()
