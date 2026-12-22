"""Heuristique spatiale, sans reconnaissance ni suivi d'identité."""
from math import hypot


def associate(detections, shape):
    height, width = shape[:2]
    people = [d for d in detections if d["label"] == "person"]
    rows = []
    for i, p in enumerate(people):
        x, y, r, b = p["box"]
        cropped = x <= 2 or r >= width-2
        rows.append(dict(id=i+1, helmet="incertain" if cropped or y <= 2 else "non détecté",
                         vest="incertain" if cropped or b >= height-2 else "non détecté"))
    proposals = []
    for gear in detections:
        kind = gear["label"]
        if kind not in ("helmet", "vest"):
            continue
        a, t, c, d = gear["box"]
        area = (c-a)*(d-t)
        candidates = []
        for i, p in enumerate(people):
            x, y, r, b = p["box"]
            w, h = r-x, b-y
            if min(w, h, area) <= 0:
                continue
            u, v = ((a+c)/2-x)/w, ((t+d)/2-y)/h
            head = kind == "helmet"
            inside = max(0, min(r,c)-max(a,x))*max(0, min(b,d)-max(t,y))/area
            if not (.04 < u < .96 and (-.08 < v < .33 if head else .16 < v < .75)):
                continue
            if inside < (.45 if head else .7) or (d-t)/h > (.45 if head else .82):
                continue
            score = inside - hypot(u-.5, v-(.1 if head else .42))
            candidates.append((score, i))
        candidates.sort(reverse=True)
        if candidates:
            score, i = candidates[0]
            if len(candidates)>1 and score-candidates[1][0] < .15:
                for s, j in candidates:
                    if score-s < .15:
                        rows[j][kind] = "incertain"
            else:
                proposals.append((score+gear["confidence"], i, kind, gear))
    for _, i, kind, gear in sorted(proposals, reverse=True, key=lambda a:a[0]):
        if rows[i][kind] != "détecté":
            rows[i][kind] = "détecté"
            gear["person_id"] = i+1
    for row in rows:
        row["review"] = any(row[k] != "détecté" for k in ("helmet","vest"))
    return rows
