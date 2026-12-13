"""Materialize the selected context-100 recipe, preserving the V4 prefix and reviewed corrections."""


def supervision(row, actions, split, index, prefix):
    label = row["label"]
    values = [row["targetDistribution"][n] for n in actions]
    demonstrated = label == "proceed" or (tuple(actions) == ("yield", "proceed") and label == "yield")
    if split == "train" and index >= prefix and demonstrated and row["teacher"] == label:
        values = [float(n == label) for n in actions]
    return {"label": label, "target": values}
