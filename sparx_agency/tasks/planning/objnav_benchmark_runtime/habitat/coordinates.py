"""Translation only, between Habitat (+Y up) and navigation ENU. No scene data."""


def habitat_to_enu(point):
    return [-float(point[2]), -float(point[0]), float(point[1])]


def enu_to_habitat(point):
    return [-float(point[1]), float(point[2]), -float(point[0])]
