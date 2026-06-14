import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np


ANNOT_DIR = "eval/global_human/annots/"
JSON_DIR = os.environ.get("HUMAN3R_3DPW_JSON_DIR", "/data/dataset/huangyuchen")


def _person_from_annotation(ann):
    smpl_param = ann["smpl_param"]
    pose = np.asarray(smpl_param["pose"], dtype=np.float32).reshape(24, 3)
    return {
        "smpl_root_pose": pose[:1],
        "smpl_body_pose": pose[1:],
        "smpl_shape": np.asarray(smpl_param["shape"], dtype=np.float32).reshape(10),
        "smpl_transl": np.asarray(smpl_param["trans"], dtype=np.float32).reshape(3),
        "smpl_gender": smpl_param["gender"],
    }


def create_annots(name):
    assert name in {"3dpw-oc", "3dpw-pc"}
    json_name = {"3dpw-oc": "3DPW_oc.json", "3dpw-pc": "3DPW_pc.json"}[name]
    json_path = os.path.join(JSON_DIR, json_name)
    out_path = os.path.join(ANNOT_DIR, f"{name}_test.pkl")

    with open(json_path, "r") as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    image_to_humans = defaultdict(list)
    for ann in data["annotations"]:
        image_to_humans[ann["image_id"]].append(_person_from_annotation(ann))

    annots = {}
    identity_pose = np.eye(4, dtype=np.float32)
    for image_id, humans in image_to_humans.items():
        image = images[image_id]
        key = os.path.join(image["sequence"], image["file_name"])
        cam_param = image["cam_param"]
        annots[key] = {
            "focal": np.asarray(cam_param["focal"], dtype=np.float32).reshape(2),
            "princpt": np.asarray(cam_param["princpt"], dtype=np.float32).reshape(2),
            "size": np.asarray([image["width"], image["height"]], dtype=np.int32),
            # OC/PC JSON SMPL params are already in camera coordinates. 3DPW-OC/PC
            # evaluation here is local/body metric only, so identity extrinsics are enough.
            "cam_poses": identity_pose.copy(),
            "humans": sorted(humans, key=lambda h: h["smpl_transl"][-1]),
        }

    os.makedirs(ANNOT_DIR, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(annots, f, protocol=pickle.HIGHEST_PROTOCOL)

    max_humans = max((len(v["humans"]) for v in annots.values()), default=0)
    print(f"Saved {len(annots)} frames to {out_path}; max_humans={max_humans}")


def create_all_annots():
    create_annots("3dpw-oc")
    create_annots("3dpw-pc")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        create_annots(sys.argv[1])
    else:
        create_all_annots()
