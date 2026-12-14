"""Helper functions adapted from VG150 vg_to_roidb.py."""
import string
import numpy as np
from tqdm import tqdm


def sentence_preprocess(phrase):
    """Lowercase, clean unicode chars, remove ASCII punctuation."""
    replacements = {
        "\u00bd": "half", "\u2014": "-", "\u2122": "", "\u00a2": "cent",
        "\u00e7": "c",  "\u00fb": "u", "\u00e9": "e", "\u00b0": " degree",
        "\u00e8": "e",  "\u2026": "",
    }
    phrase = phrase.encode("utf-8").decode("utf-8")
    phrase = phrase.lstrip(" ").rstrip(" ")
    for k, v in replacements.items():
        phrase = phrase.replace(k, v)
    return phrase.lower().translate(str.maketrans("", "", string.punctuation))


def make_alias_dict(dict_file):
    """Read a comma-separated alias file; return {alias: canonical} and the canonical forms."""
    out_dict = {}
    vocab = []
    for line in open(dict_file, "r"):
        alias = line.strip("\n").strip("\r").split(",")
        alias_target = alias[0] if alias[0] not in out_dict else out_dict[alias[0]]
        for a in alias:
            out_dict[a] = alias_target
        vocab.append(alias_target)
    return out_dict, vocab


def make_list(list_file):
    """Read a plain-text list file into a Python list."""
    return [line.strip("\n").strip("\r") for line in open(list_file)]


def preprocess_object_labels(data, alias_dict={}):
    """Lowercase & alias-resolve every object label in-place."""
    for img in data:
        for obj in img["objects"]:
            obj["ids"] = [obj["object_id"]]
            names = []
            for name in obj["names"]:
                label = sentence_preprocess(name)
                if label in alias_dict:
                    label = alias_dict[label]
                names.append(label)
            obj["names"] = names


def preprocess_predicates(data, alias_dict={}):
    """Lowercase & alias-resolve every predicate in-place."""
    for img in data:
        for relation in img["relationships"]:
            predicate = sentence_preprocess(relation["predicate"])
            if predicate in alias_dict:
                predicate = alias_dict[predicate]
            relation["predicate"] = predicate


def extract_object_token(data, num_tokens, obj_list=[], verbose=True):
    """Return the num_tokens most frequent object names (optionally filtered by obj_list)."""
    token_counter = Counter()
    for img in data:
        for region in img["objects"]:
            for name in region["names"]:
                if not obj_list or name in obj_list:
                    token_counter.update([name])
    tokens = set()
    token_counter_return = {}
    for token, count in token_counter.most_common():
        tokens.add(token)
        token_counter_return[token] = count
        if len(tokens) == num_tokens:
            break
    if verbose:
        print(f"Keeping {len(tokens)} / {len(token_counter)} objects")
    return tokens, token_counter_return


def extract_predicate_token(data, num_tokens, pred_list=[], verbose=True):
    """Return the num_tokens most frequent predicates (optionally filtered by pred_list)."""
    token_counter = Counter()
    for img in data:
        for relation in img["relationships"]:
            predicate = relation["predicate"]
            if not pred_list or predicate in pred_list:
                token_counter.update([predicate])
    tokens = set()
    token_counter_return = {}
    for token, count in token_counter.most_common():
        tokens.add(token)
        token_counter_return[token] = count
        if len(tokens) == num_tokens:
            break
    if verbose:
        print(f"Keeping {len(tokens)} / {len(token_counter)} predicates")
    return tokens, token_counter_return


def sync_objects(obj_data, rel_data):
    """Add objects referenced in relationships but missing from objects list."""
    for i in range(len(obj_data)):
        assert obj_data[i]["image_id"] == rel_data[i]["image_id"]
        objs = obj_data[i]["objects"]
        rels = rel_data[i]["relationships"]
        ids = {obj["object_id"] for obj in objs}
        for rel in rels:
            for role in ("subject", "object"):
                ro = rel[role]
                if ro["object_id"] not in ids:
                    ro["names"] = [ro["name"]] if "name" in ro else ro.get("names", [""])
                    objs.append(ro)
                    ids.add(ro["object_id"])
        obj_data[i]["objects"] = objs


def obj_rel_cross_check(obj_data, rel_data, verbose=False):
    """Sanity check: verify subjects/objects in rels exist in obj_data."""
    num_correct = 0
    total_rel = 0
    for i in range(len(obj_data)):
        assert obj_data[i]["image_id"] == rel_data[i]["image_id"]
        ids = {obj["object_id"] for obj in obj_data[i]["objects"]}
        for rel in rel_data[i]["relationships"]:
            if rel["subject"]["object_id"] in ids and rel["object"]["object_id"] in ids:
                num_correct += 1
            elif verbose:
                if rel["subject"]["object_id"] not in ids:
                    print(f"{rel['subject']['object_id']} not found in image {i}")
                if rel["object"]["object_id"] not in ids:
                    print(f"{rel['object']['object_id']} not found in image {i}")
            total_rel += 1
    print(f"cross check: {num_correct}/{total_rel} relationships are correct")


def filter_by_idx(data, valid_list):
    """Keep only the entries at positions listed in valid_list."""
    return [data[i] for i in valid_list]


def filter_object_boxes(data, heights, widths, area_frac_thresh):
    """Remove bounding boxes whose area is below area_frac_thresh of the image area."""
    thresh_count = 0
    all_count = 0
    for i, img in enumerate(data):
        filtered_obj = []
        area = float(heights[i] * widths[i])
        for obj in img["objects"]:
            if float(obj["h"] * obj["w"]) > area * area_frac_thresh:
                filtered_obj.append(obj)
                thresh_count += 1
            all_count += 1
        img["objects"] = filtered_obj
    print(f"box threshold: keeping {thresh_count}/{all_count} boxes")


def merge_duplicate_boxes(data):
    """Merge overlapping / near-duplicate bounding boxes in-place."""

    def _to_xyxy(obj):
        return np.array([obj["x"], obj["y"],
                         obj["x"] + obj["w"], obj["y"] + obj["h"]], dtype=np.int32)

    def _iou(b1, b2):
        if b1[2] <= b2[0] or b1[3] <= b2[1] or b1[0] >= b2[2] or b1[1] >= b2[3]:
            return 0.0
        b1b2 = np.vstack([b1, b2])
        minc, maxc = np.min(b1b2, 0), np.max(b1b2, 0)
        union_area = (maxc[2] - minc[0]) * (maxc[3] - minc[1])
        int_area   = (minc[2] - maxc[0]) * (minc[3] - maxc[1])
        return float(int_area) / float(union_area)

    def _inside(b1, b2):
        return b1[0] >= b2[0] and b1[1] >= b2[1] and b1[2] <= b2[2] and b1[3] <= b2[3]

    def _overlap(o1, o2):
        b1, b2 = _to_xyxy(o1), _to_xyxy(o2)
        iou = _iou(b1, b2)
        if all(b1 == b2) or iou > 0.9:
            return 1
        elif (_inside(b1, b2) or _inside(b2, b1)) and o1["names"][0] == o2["names"][0]:
            return 2
        elif iou > 0.6 and o1["names"][0] == o2["names"][0]:
            return 3
        return 0

    num_merged = {1: 0, 2: 0, 3: 0}
    print("Merging duplicate boxes...")
    for img in tqdm(data, desc="merge_duplicate_boxes"):
        objs = img["objects"]
        n = len(objs)
        for i in range(n):
            if "M_TYPE" in objs[i]:
                continue
            merged = []
            for j in range(i + 1, n):
                if "M_TYPE" in objs[j]:
                    continue
                ot = _overlap(objs[i], objs[j])
                if ot > 0:
                    objs[j]["M_TYPE"] = ot
                    merged.append(objs[j])
            objs[i]["mobjs"] = merged

        filtered, merged_n = [], 0
        for obj in objs:
            if "M_TYPE" not in obj:
                ids   = [obj["object_id"]]
                dims  = [_to_xyxy(obj)]
                ptype = 1
                for mo in obj["mobjs"]:
                    ids.append(mo["object_id"])
                    obj["names"].extend(mo["names"])
                    dims.append(_to_xyxy(mo))
                    if mo["M_TYPE"] > ptype:
                        ptype = mo["M_TYPE"]
                merged_n += len(ids)
                obj["ids"] = ids
                mdims = np.zeros(4)
                if ptype > 1:
                    mdims[:2] = np.min(np.vstack(dims)[:, :2], 0)
                    mdims[2:] = np.max(np.vstack(dims)[:, 2:], 0)
                else:
                    mdims = np.mean(np.vstack(dims), 0)
                obj["x"] = int(mdims[0]); obj["y"] = int(mdims[1])
                obj["w"] = int(mdims[2] - mdims[0]); obj["h"] = int(mdims[3] - mdims[1])
                num_merged[ptype] += len(obj["mobjs"])
                obj["mobjs"] = None
                obj["names"] = list(set(obj["names"]))
                filtered.append(obj)
            else:
                assert "mobjs" not in obj
        img["objects"] = filtered
        assert merged_n == n

    print("Merged boxes per overlap type:", num_merged)
