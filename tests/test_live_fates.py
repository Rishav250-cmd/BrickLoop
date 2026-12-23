"""Live filter fates: every proposal records the stage that kept or dropped it, the "Not a part" / background
memories need DINOv2 AND colour, the containment exception, the live surfacing rule, "Why not detected?"."""

import numpy as np

from core.camera_worker import Analyzer, fate_label
from core.live import ProposalGate, explain_region
from core.novelty import NoveltyDetector, split_similarity


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def _feature(dino, hsv):
    """512-d novelty feature from a 384-d DINOv2 part and a 128-d colour histogram (as _combined_feature)."""
    return _unit(np.concatenate((0.7 * _unit(dino), 0.3 * _unit(hsv))))


def _detector(config, prototypes=None):
    detector = object.__new__(NoveltyDetector)
    detector.config = config
    detector.prototypes = prototypes
    detector.last_fates = []
    return detector


class _Prototypes:
    def __init__(self, ignored=None, own=None, best=(None, 0.0)):
        self.ignored, self.own, self.best = ignored, own, best

    def is_ignored(self, feature, thr=0.80):
        return bool(split_similarity(self.ignored, feature)[2].max() >= thr)

    def class_similarity(self, embedding, class_id, k=3):
        return self.own

    def query(self, embedding, k=5):
        return self.best


rng = np.random.default_rng(0)
SHAPE = rng.normal(size=384)                # DINOv2 of an answered "Not a part" object
GREY = np.abs(rng.normal(size=128))         # its colour histogram
BLUE = np.zeros(128); BLUE[5] = 1.0          # a differently coloured part


def test_not_a_part_needs_dino_and_colour():
    ignored = _feature(SHAPE, GREY)[None]
    live = _detector({"ignore_min_dino": 0.88, "ignore_min_hsv": 0.70}, _Prototypes(ignored))
    same = _feature(SHAPE + 0.05 * rng.normal(size=384), GREY)
    hit, detail = live._ignored_match(same)
    assert hit and detail["dino"] > 0.88 and detail["hsv"] > 0.99
    other_colour = _feature(SHAPE, BLUE)      # same shape, new colour: a new part, not the background
    hit, detail = live._ignored_match(other_colour)
    assert not hit and detail["dino"] > 0.99 and detail["hsv"] < 0.70
    similar_shape = _feature(SHAPE + 0.9 * rng.normal(size=384), GREY)
    hit, detail = live._ignored_match(similar_shape)
    assert not hit and detail["dino"] < 0.88
    legacy = _detector({}, _Prototypes(ignored))   # replay (no live keys): combined similarity >= 0.80
    hit, detail = legacy._ignored_match(same)
    assert hit and "similarity" in detail


def test_background_gate_needs_dino_and_colour():
    from core.live import BackgroundStore

    store = BackgroundStore("/nonexistent-dir-for-test")
    store.add(_feature(SHAPE, GREY)[None])
    gate = ProposalGate(background=store, background_min_dino=0.60, background_min_hsv=0.70)
    background = {"cluster_embedding": _feature(SHAPE, GREY), "embedding": None}
    assert gate.feature(background) == "background"
    assert background["_gate_feature"]["dino"] > 0.99
    new_part = {"cluster_embedding": _feature(SHAPE, BLUE), "embedding": None, "long": False}
    assert gate.feature(new_part) is None      # same shape, other colour: kept


def test_geometry_fates_are_recorded():
    gate = ProposalGate(roi=[0.25, 0.25, 0.75, 0.75])
    outside = {"bbox": [20, 20, 80, 80], "polygon": [[20, 20], [80, 20], [80, 80], [20, 80]]}
    thin = {"bbox": [500, 300, 800, 380], "polygon": [[500, 300], [800, 370], [800, 380], [500, 310]]}
    kept, dropped = gate.geometry([outside, thin], (720, 1280, 3))
    assert kept == [] and dropped == {"roi": 1, "shape": 1}
    assert outside["_gate"][0] == "roi" and "inside" in outside["_gate"][1]
    assert thin["_gate"][0] == "shape" and thin["_gate"][1]["min_side"] < 12


def test_containment_exception_for_unlike_or_taught_class():
    class Connection:
        def execute(self, *_):
            class Rows:
                def fetchall(self):
                    return [(11,)]           # yellow_pen is a taught (LEARNING) class
            return Rows()

    class Inference:
        connection = Connection()

    proposal = {"bbox": [110, 110, 190, 150], "polygon": None}
    holder = {"bbox": [100, 100, 200, 160], "class_id": 7, "confidence": 0.9, "polygon": None,
              "embedding": np.ones(384, np.float32)}
    config = {"containment_check": True, "containment_min_class_sim": 0.75, "known_conf": 0.5,
              "suggest_threshold": 0.65}
    detector = _detector(config, _Prototypes(own=0.6, best=(7, 0.6)))
    detector.inference = Inference()
    override = detector._containment_override(proposal, [holder], (720, 1280, 3))
    assert override and override["why"] == "model detection unlike its class"
    detector.prototypes = _Prototypes(own=0.80, best=(11, 0.86))   # v4 says beam_1x5_yellow, looks like the pen
    override = detector._containment_override(proposal, [holder], (720, 1280, 3))
    assert override and override["why"] == "looks more like a taught class" and override["best_class_id"] == 11
    detector.prototypes = _Prototypes(own=0.90, best=(7, 0.90))    # a real beam: stays dropped
    assert detector._containment_override(proposal, [holder], (720, 1280, 3)) is None
    detector.config = dict(config, containment_check=False)       # replay: no exception
    detector.prototypes = _Prototypes(own=0.6, best=(7, 0.6))
    assert detector._containment_override(proposal, [holder], (720, 1280, 3)) is None


def test_live_surfacing_needs_three_sightings_within_four_seconds():
    detector = _detector({"min_cluster_members": 3, "min_cluster_keyframes": 2, "surface_window_s": 4.0,
                          "surface_sightings": 3, "surface_coherence": 0.7})
    members = [[1, 0.05], [1, 0.0], [1, -0.05]]
    cluster = {"status": "pending", "n_members": 3, "member_embeddings": members,
               "sightings": [[0.0, [0, 0, 1, 1]], [3.0, [0, 0, 1, 1]], [7.5, [0, 0, 1, 1]]]}
    assert detector._cluster_status(cluster) == "pending"          # spread over 7.5 s
    cluster["sightings"].append([8.9, [0, 0, 1, 1]])               # 3.0 is > 4 s before 7.5 / 8.9
    assert detector._cluster_status(cluster) == "pending"
    cluster["sightings"].append([9.4, [0, 0, 1, 1]])               # 7.5, 8.9, 9.4 within 4 s
    assert detector._cluster_status(cluster) == "asked"
    cluster["member_embeddings"] = [[1, 0], [0, 1], [-1, 0]]        # incoherent: never surfaced
    assert detector._cluster_status(cluster) == "pending"


def test_recent_cluster_absorbs_a_changed_track_id():
    detector = _detector({"surface_window_s": 4.0})
    cluster = {"id": 3, "mean_embedding": _unit([1, 0.1]).tolist(), "sightings": [[10.0, [100, 100, 150, 150]]]}
    proposal = {"bbox": [104, 102, 154, 152], "cluster_embedding": _unit([1, 0.12])}
    assert detector._recent_cluster_at(proposal, [cluster], 12.0) is cluster
    assert detector._recent_cluster_at(proposal, [cluster], 15.0) is None       # sighting too old
    far = dict(proposal, bbox=[400, 400, 450, 450])
    assert detector._recent_cluster_at(far, [cluster], 12.0) is None


def test_fate_records_stage_and_rounded_detail():
    detector = _detector({})
    detector._fate({"bbox": [1.234, 2, 3, 4], "source": "fastsam"}, "not a part", dino=np.float32(0.91234), hsv=0.7567)
    detector._fate({"bbox": [5, 6, 7, 8]}, "novel: surfaced", kept=True, cluster_id=4)
    first, second = detector.last_fates
    assert first == {"bbox": [1.2, 2.0, 3.0, 4.0], "source": "fastsam", "stage": "not a part", "kept": False,
                     "detail": {"dino": 0.912, "hsv": 0.757}}
    assert second["kept"] and second["detail"] == {"cluster_id": 4}
    assert fate_label(first) == "not a part d0.91 h0.76"


def test_why_not_detected_names_the_stage():
    keyframe = {"objects": [{"kind": "model", "bbox": [600, 300, 700, 360], "class_name": "beam_1x5_yellow",
                             "confidence": 0.81, "suppressed": False}],
                "fates": [{"bbox": [100, 100, 160, 150], "source": "fastsam", "stage": "not a part", "kept": False,
                           "detail": {"dino": 0.9, "hsv": 0.8}},
                          {"bbox": [98, 96, 170, 160], "source": "blobs", "stage": "duplicate", "kept": False,
                           "detail": {}},
                          {"bbox": [605, 302, 698, 358], "source": "fastsam", "stage": "known part", "kept": False,
                           "detail": {"class_id": 7}}]}
    answer = explain_region(keyframe, [95, 95, 165, 155])
    assert answer["stage"] == "not a part" and "DINOv2 AND colour" in answer["verdict"]
    assert [f["stage"] for f in answer["others"]] == ["duplicate"]
    answer = explain_region(keyframe, [600, 300, 700, 360])
    assert answer["stage"] == "known part" and "beam_1x5_yellow 0.81" in answer["verdict"]
    assert explain_region(keyframe, [900, 500, 950, 550])["stage"] == "no proposal"
    assert explain_region({"fates": [], "skip_reason": "blur"}, [0, 0, 5, 5])["stage"] == "skipped"


def test_hidden_model_detection_needs_colour_match_when_known():
    analyzer = object.__new__(Analyzer)
    analyzer.suppress_threshold, analyzer.suppress_min_hsv = 0.88, 0.70
    shape = _unit(SHAPE)
    analyzer.suppression = shape[None]
    image = np.zeros((100, 100, 3), np.uint8)
    image[:, :50] = (200, 30, 30)              # red left half, blue right half (RGB)
    image[:, 50:] = (30, 30, 200)
    from core.novelty import NoveltyDetector as N
    red_hist = N._combined_feature(image, {"bbox": [0, 0, 50, 100]}, np.ones(384, np.float32))[384:]
    analyzer.suppression_hsv = [red_hist / np.linalg.norm(red_hist)]   # "Not a part" was given on a red thing
    red = {"bbox": [0, 0, 50, 100], "polygon": None}
    blue = {"bbox": [50, 0, 100, 100], "polygon": None}
    matches = analyzer._suppressed(image, [red, blue], np.stack([shape, shape]))
    assert matches[0] is not None and matches[0]["dino"] > 0.99 and matches[0]["hsv"] > 0.9
    assert matches[1] is None                  # same look to DINOv2, other colour: shown
    analyzer.suppression_hsv = [None]          # background row (no frame): DINOv2 only
    assert all(m is not None for m in analyzer._suppressed(image, [red, blue], np.stack([shape, shape])))
    assert analyzer._suppressed(image, [red], (shape * 0 + _unit(rng.normal(size=384)))[None])[0] is None


def _grey_hist(seed):
    """Colour histogram of an unsaturated object: all mass in the two lowest saturation bins, hue random."""
    hist = np.zeros((16, 8))
    hist[:, :2] = np.random.default_rng(seed).random((16, 2)) ** 4
    return hist.reshape(-1)


def test_grey_objects_skip_the_colour_test_but_need_a_strong_shape_match():
    from core.live import BackgroundStore
    from core.novelty import grey_share

    light_then, light_now = _feature(SHAPE, _grey_hist(1)), _feature(SHAPE + 0.1 * rng.normal(size=384), _grey_hist(2))
    assert grey_share(light_now)[0] > 0.99 and grey_share(_feature(SHAPE, GREY))[0] < 0.5
    dino, hsv, _ = split_similarity(light_then[None], light_now)
    assert dino[0] > 0.9 and hsv[0] < 0.7                       # same white ceiling light, hue noise
    store = BackgroundStore("/nonexistent-dir-for-test")
    store.add(light_then[None])
    gate = ProposalGate(background=store, background_min_dino=0.60, background_min_hsv=0.70, grey_min_dino=0.85)
    assert gate.feature({"cluster_embedding": light_now, "embedding": None}) == "background"
    grey_part = _feature(SHAPE + 1.2 * rng.normal(size=384), _grey_hist(3))   # a black part, other shape
    assert split_similarity(light_then[None], grey_part)[0][0] < 0.85
    assert gate.feature({"cluster_embedding": grey_part, "embedding": None, "long": False}) is None
    live = _detector({"ignore_min_dino": 0.88, "ignore_min_hsv": 0.70, "grey_min_dino": 0.85},
                     _Prototypes(light_then[None]))
    assert live._ignored_match(light_now)[0]                    # "Not a part" on a grey object holds
    assert not live._ignored_match(_feature(SHAPE, BLUE))[0]    # a coloured part with that shape does not
