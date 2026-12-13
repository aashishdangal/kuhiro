import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.features import embeddings as emb
from src.models.embedding_models import group_embeddings

MEAN = np.zeros(3, dtype=np.float32)
STD = np.ones(3, dtype=np.float32)


def test_whole_frame_is_kept_not_centre_cropped(tmp_path):
    """A portrait photo with sky (red band) at the very top must keep it after resizing."""
    arr = np.zeros((400, 200, 3), dtype=np.uint8)
    arr[:40] = [255, 0, 0]                       # top 10%: the "sky"
    arr[40:] = [0, 0, 255]
    Image.fromarray(arr).save(tmp_path / "p.png")
    x = emb.load_image(str(tmp_path / "p.png"), 224, MEAN, STD)
    assert x.shape == (3, 224, 224)
    assert x[0, :15].mean() > 0.9                # red survives at the top: no crop
    assert x[2, -15:].mean() > 0.9


def test_exif_rotation_is_applied(tmp_path):
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    arr[:, :20] = [255, 0, 0]                    # red on the LEFT edge as stored
    im = Image.fromarray(arr)
    exif = im.getexif(); exif[0x0112] = 6        # phone flag: rotate 90 degrees clockwise to view
    im.save(tmp_path / "r.jpg", exif=exif, quality=95)
    x = emb.load_image(str(tmp_path / "r.jpg"), 64, MEAN, STD)
    assert x[0, :8].mean() > 0.7                 # left edge rotated clockwise ends up on top


def test_pick_device_returns_a_device():
    d = emb.pick_device()
    assert isinstance(d, torch.device)
    if torch.cuda.is_available():
        biggest = max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        assert d.index == biggest


def test_group_embeddings_average_photos_within_a_group(tmp_path):
    np.savez(tmp_path / "e.npz", image_id=np.array(["a", "b", "c"]),
             embedding=np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]], dtype=np.float32))
    pool = pd.DataFrame({"source": ["mapillary"] * 3, "group": ["g1", "g1", "g2"], "image_id": ["a", "b", "c"]})
    g = group_embeddings(tmp_path / "e.npz", pool).set_index("group")
    assert g.loc["g1", "emb_0"] == 2.0 and g.loc["g1", "emb_1"] == 3.0
    assert g.loc["g2", "emb_0"] == 10.0
