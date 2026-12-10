"""Which cameras show which annotated objects: project nuScenes 3D boxes into the six keyframe images.

For every frame in nus_frames.jsonl and every camera, lists the visible annotated objects (at least one box corner
projects inside the image in front of the camera, nuScenes visibility level >= 2) with their NuScenes-QA category
and status. Output: view_labels.json {frame: {camera: [[category, status], ...]}}.
"""
import json, sys
import numpy as np

META, FRAMES, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CAT = {"vehicle.car": "car", "vehicle.truck": "truck", "vehicle.bus.bendy": "bus", "vehicle.bus.rigid": "bus", "vehicle.trailer": "trailer",
       "vehicle.construction": "construction vehicle", "vehicle.motorcycle": "motorcycle", "vehicle.bicycle": "bicycle",
       "movable_object.trafficcone": "traffic cone", "movable_object.barrier": "barrier"}
STATUS = {"vehicle.moving": "moving", "vehicle.parked": "parked", "vehicle.stopped": "stopped", "pedestrian.moving": "moving",
          "pedestrian.standing": "standing", "pedestrian.sitting_lying_down": "not standing", "cycle.with_rider": "with rider", "cycle.without_rider": "without rider"}
W, H = 1600, 900


def load(n):
    print("loading", n, flush=True)
    return json.load(open(f"{META}/{n}.json"))


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


frames = [json.loads(l) for l in open(FRAMES)]
need = {f["frame"] for f in frames}
fname_to_cam = {}
for f in frames:
    for cam, rel in f["views"]:
        fname_to_cam[rel.split("/")[-1]] = (f["frame"], cam)

cats = {c["token"]: c["name"] for c in load("category")}
inst = {i["token"]: cats[i["category_token"]] for i in load("instance")}
attrs = {a["token"]: a["name"] for a in load("attribute")}
cs = {c["token"]: c for c in load("calibrated_sensor")}
sd_need = {}
for sd in load("sample_data"):
    fn = sd["filename"].split("/")[-1]
    if fn in fname_to_cam:
        sd_need[fn] = sd
print("camera records", len(sd_need), flush=True)
ep_need = {sd["ego_pose_token"] for sd in sd_need.values()}
ep = {e["token"]: e for e in load("ego_pose") if e["token"] in ep_need}
anns = {}
for a in load("sample_annotation"):
    if a["sample_token"] in need:
        anns.setdefault(a["sample_token"], []).append(a)

out = {}
for fn, sd in sd_need.items():
    frame, cam = fname_to_cam[fn]
    c = cs[sd["calibrated_sensor_token"]]
    e = ep[sd["ego_pose_token"]]
    Re, te = quat_to_R(e["rotation"]), np.array(e["translation"])
    Rc, tc = quat_to_R(c["rotation"]), np.array(c["translation"])
    K = np.array(c["camera_intrinsic"])
    vis = []
    for a in anns.get(frame, []):
        name = inst[a["instance_token"]]
        cat = next((v for k, v in CAT.items() if name.startswith(k)), "pedestrian" if name.startswith("human.pedestrian") else None)
        if cat is None or int(a["visibility_token"] or 0) < 2:
            continue
        l, w_, h = a["size"][1], a["size"][0], a["size"][2]
        R = quat_to_R(a["rotation"])
        corners = np.array([[sx * l / 2, sy * w_ / 2, sz * h / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) @ R.T + np.array(a["translation"])
        pe = (corners - te) @ Re
        pc = (pe - tc) @ Rc
        front = pc[:, 2] > 0.5
        if not front.any():
            continue
        uv = (pc[front] @ K.T)
        uv = uv[:, :2] / uv[:, 2:3]
        if ((uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)).any():
            st = next((STATUS[attrs[t]] for t in a["attribute_tokens"] if attrs[t] in STATUS), "")
            vis.append([cat, st])
    out.setdefault(frame, {})[cam] = vis
json.dump(out, open(OUT, "w"))
print("frames", len(out), "mean objects per camera", np.mean([len(v) for f in out.values() for v in f.values()]))
