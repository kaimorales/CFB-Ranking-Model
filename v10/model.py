"""Game evidence in point units. Venue is removed once by the V9 solver."""


def measures(game, ids, box):
    if box is None:
        return None
    h, a = ids[game["home"]], ids[game["away"]]
    if set(box) != {h, a}:
        raise ValueError(f"Wrong play participants in {game['id']}")
    success = 100 * (box[h]["success"] - box[a]["success"])
    yards = 10 * (box[h]["capped_ypp"] - box[a]["capped_ypp"])
    return success, yards


def margins(score, stats):
    success, yards = stats if stats is not None else (score, score)
    return {
        "v10": (2 * score + success + yards) / 4,
        "success": (score + success) / 2,
        "yards": (score + yards) / 2,
        "plays": (success + yards) / 2,
        "score": score,
    }
