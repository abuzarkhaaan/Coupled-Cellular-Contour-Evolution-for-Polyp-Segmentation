"""Perceptual-hash duplicate detection."""


def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def dedupe(rows, max_dist=0):
    """Keep the first frame of each duplicate set and mark the others."""
    kept, out = [], []
    for row in rows:
        match = next((k for k in kept if hamming(k["phash"], row["phash"]) <= max_dist), None)
        if match is None:
            kept.append(row)
            out.append(dict(row, duplicate_decision="keep", matched_duplicate=""))
        else:
            out.append(dict(row, duplicate_decision="duplicate",
                            matched_duplicate=match["image_id"]))
    return out
