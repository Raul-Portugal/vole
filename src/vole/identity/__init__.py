"""Learned identity for animals sharing an arena (session 17).

The fast tracker for several animals (``vole.tracking.classical.multi``) follows the animals frame to frame
and cuts its tracks at every contact, where names may be exchanged. This package learns what each animal
looks like from the stretches where it is alone, and uses that to say which animal leaves each contact.

The method follows idtracker.ai's contrastive approach (Torrents, Costa and de Polavieja 2025, bioRxiv
10.1101/2025.05.30.657023, CC BY 4.0; reimplemented from the paper, no code copied):

- *fragments*: the stretches of one track between contacts, each certainly one animal;
- a small network turns each picture of an animal into 8 numbers; it is trained so that two pictures from
  one fragment lie close together and two pictures from fragments seen at the same moment (certainly two
  different animals) lie far apart. No one labels anything;
- the pictures are grouped into as many groups as there are animals (k-means), each fragment takes the
  group most of its pictures fall into, never one already held by a fragment seen at the same moment;
- at each contact, the groups of the fragments entering and leaving it say whether names were exchanged.

Training needs PyTorch (the ``train`` extra); it uses an NVIDIA GPU (CUDA) or an Apple GPU when there is
one and the CPU otherwise. ``crops`` and ``fragments`` need only NumPy and OpenCV.
"""

from .crops import CROP_PX, CropStore, crop_animal
from .fragments import Fragments, IdentityResult, assign_identities, build_fragments

__all__ = [
    "CROP_PX",
    "CropStore",
    "Fragments",
    "IdentityResult",
    "assign_identities",
    "build_fragments",
    "crop_animal",
]
