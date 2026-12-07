"""Shared DenseNet121 feature extractor and the 3072-dimensional descriptor.

The descriptor concatenates global-average / global-max / global-min pooling
over the 1024-channel feature maps of the final dense block (1024 x 3 = 3072).
This module is used by both the offline feature extraction script and the
NSGA-II virtual lab.
"""
import re
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models

# ImageNet statistics required by the pretrained backbone.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_densenet_extractor(weights_path, device):
    """Load an ImageNet-pretrained DenseNet121 and return its ``features`` trunk.

    The key-renaming below reconciles the dense-block naming convention of the
    legacy checkpoint with the current ``torchvision`` model.
    """
    densenet = models.densenet121(weights=None)
    state_dict = torch.load(weights_path, map_location="cpu")

    pattern = re.compile(
        r"^(.*denselayer\d+\.(?:norm|relu|conv))\.([12])\.(weight|bias|running_mean|running_var)$"
    )
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        match = pattern.match(k)
        if match:
            new_key = match.group(1) + match.group(2) + "." + match.group(3)
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v

    densenet.load_state_dict(new_state_dict)
    extractor = densenet.features
    extractor.eval()
    extractor.to(device)
    return extractor


def densenet_descriptors(extractor, x):
    """Extract the 3072-d descriptor from a batch of normalized 3-channel images.

    Parameters
    ----------
    extractor : torch.nn.Module
        ``densenet.features`` in evaluation mode.
    x : torch.Tensor
        Batch of shape [B, 3, H, W], already normalized with ImageNet statistics.

    Returns
    -------
    numpy.ndarray
        3072-dimensional vector: concatenation of the batch-mean of global
        average, global max, and global min pooling over the final feature maps.
    """
    with torch.no_grad():
        raw = extractor(x)
        # The features trunk has no activation on its output; apply ReLU manually.
        spatial = F.relu(raw, inplace=True)
        gap = F.adaptive_avg_pool2d(spatial, (1, 1)).squeeze(-1).squeeze(-1)
        gmp = F.adaptive_max_pool2d(spatial, (1, 1)).squeeze(-1).squeeze(-1)
        gmin = -F.adaptive_max_pool2d(-spatial, (1, 1)).squeeze(-1).squeeze(-1)

    gap = gap.cpu().numpy()
    gmp = gmp.cpu().numpy()
    gmin = gmin.cpu().numpy()
    return np.concatenate([gap.mean(axis=0), gmp.mean(axis=0), gmin.mean(axis=0)])
