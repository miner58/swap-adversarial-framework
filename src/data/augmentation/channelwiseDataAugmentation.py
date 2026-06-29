import random
from collections import defaultdict
from typing import List, Tuple, Union

import torch


def _get_swap_probabilities(num_channels: int, method: str, p: float = 0.5) -> torch.Tensor:
    if method == "normal":
        return torch.abs(torch.randn(num_channels)) % 1.0
    if method == "beta":
        return torch.distributions.Beta(0.5, 0.5).sample((num_channels,))
    if method == "uniform":
        return torch.full((num_channels,), p)
    if method == "deterministic":
        return torch.full((num_channels,), 1.0)
    raise ValueError(f"Unsupported swap probability method: {method}")


def _decide_swap(swap_probabilities: torch.Tensor) -> torch.Tensor:
    return torch.bernoulli(swap_probabilities).bool()


class CorticalRegionChannelSwap:
    def __init__(self, channel_num: int, cortical_regions: List[List[int]], swap_probability_method: str):
        self.channel_num = channel_num
        self.cortical_regions = cortical_regions
        self.swap_probability_method = swap_probability_method

        all_channels = [ch for region in cortical_regions for ch in region]
        if any(ch >= channel_num or ch < 0 for ch in all_channels):
            raise ValueError(f"Invalid channel indices in cortical_regions. Must be in range [0, {channel_num - 1}]")

    def __call__(self, data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        data_tensor, _, _ = data
        augmented_data = data_tensor.clone()
        actual_channels = data_tensor.shape[1]
        max_channels = min(self.channel_num, actual_channels)

        swap_probabilities = _get_swap_probabilities(max_channels, self.swap_probability_method)

        for region in self.cortical_regions:
            region_channels = [i for i in region if i < max_channels]
            if len(region_channels) < 2:
                continue

            region_swap_probabilities = swap_probabilities[region_channels]
            region_swap_decisions = _decide_swap(region_swap_probabilities)
            swap_indices = [i for i, swap in zip(region_channels, region_swap_decisions) if swap]

            if len(swap_indices) < 2:
                continue

            shuffled_indices = random.sample(swap_indices, len(swap_indices))
            original_region_data = augmented_data[:, swap_indices, :, :].clone()

            for original_idx, shuffled_idx in zip(swap_indices, shuffled_indices):
                source_pos = swap_indices.index(shuffled_idx)
                augmented_data[:, original_idx, :, :] = original_region_data[:, source_pos, :, :]

        return augmented_data


class SubjectLevelChannelSwap:
    def __init__(
        self,
        channel_num: int,
        swap_probability_method: str,
        num_domain_classes: int,
        enable_soft_labels: bool = False,
        sample_probability_method: str = "uniform",
        use_legacy_method: bool = False,
        debug: bool = False,
    ):
        self.channel_num = channel_num
        self.swap_probability_method = swap_probability_method
        self.sample_probability_method = sample_probability_method
        self.num_domain_classes = num_domain_classes
        self.use_legacy_method = use_legacy_method
        self.debug = debug
        self.enable_soft_labels = enable_soft_labels

    def __call__(self, data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if self.use_legacy_method:
            return self._legacy_balanced_swap(data)
        return self._probabilistic_pool_based_swap(data)

    def _legacy_balanced_swap(self, data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        data_tensor, y_labels, domain_labels = data

        if domain_labels is None:
            raise ValueError("domain_labels must be provided for SubjectLevelChannelSwap.")
        if y_labels is None:
            raise ValueError("y_labels must be provided for SubjectLevelChannelSwap.")

        augmented_data = data_tensor.clone()
        subjects_in_batch = torch.unique(domain_labels).tolist()
        if len(subjects_in_batch) < 2:
            return augmented_data

        subject_indices = {sid: (domain_labels == sid).nonzero(as_tuple=True)[0] for sid in subjects_in_batch}
        actual_channels = data_tensor.shape[1]
        max_channels = min(self.channel_num, actual_channels)
        channels_to_swap = _decide_swap(_get_swap_probabilities(max_channels, self.swap_probability_method))

        for channel_idx in torch.where(channels_to_swap)[0]:
            shuffled_subjects = random.sample(subjects_in_batch, len(subjects_in_batch))
            subject_map = {orig: shuffled for orig, shuffled in zip(subjects_in_batch, shuffled_subjects)}
            temp_channel_data = augmented_data[:, channel_idx, :, :].clone()

            for orig_subject, target_subject in subject_map.items():
                orig_indices, target_indices = subject_indices[orig_subject], subject_indices[target_subject]
                if len(orig_indices) != len(target_indices):
                    continue
                for orig_idx, target_idx in zip(orig_indices, target_indices):
                    if y_labels[orig_idx] == y_labels[target_idx]:
                        augmented_data[target_idx, channel_idx, :, :] = temp_channel_data[orig_idx]

        return augmented_data

    def _probabilistic_pool_based_swap(self, data: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        data_tensor, y_labels, domain_labels = data

        if domain_labels is None:
            raise ValueError("domain_labels must be provided for SubjectLevelChannelSwap.")
        if y_labels is None:
            raise ValueError("y_labels must be provided for SubjectLevelChannelSwap.")

        augmented_data = data_tensor.clone()
        subjects_in_batch = torch.unique(domain_labels).tolist()
        if len(subjects_in_batch) < 2:
            return augmented_data

        sample_swap_probabilities = _get_swap_probabilities(
            num_channels=data_tensor.shape[0],
            method=self.sample_probability_method,
        )
        sample_swap_decisions = _decide_swap(sample_swap_probabilities)

        actual_channels = data_tensor.shape[1]
        max_channels = min(self.channel_num, actual_channels)
        channel_swap_probabilities = _get_swap_probabilities(
            num_channels=max_channels,
            method=self.swap_probability_method,
        )
        channel_swap_decisions = _decide_swap(channel_swap_probabilities)

        class_subject_pools = defaultdict(lambda: defaultdict(list))
        for idx, (cls, subj) in enumerate(zip(y_labels, domain_labels)):
            class_subject_pools[cls.item()][subj.item()].append(idx)

        temp_channel_data = augmented_data.clone()

        for sample_idx in range(data_tensor.shape[0]):
            if not sample_swap_decisions[sample_idx]:
                continue

            current_class = y_labels[sample_idx].item()
            current_subject = domain_labels[sample_idx].item()

            other_subject_pools = {
                subj: indices
                for subj, indices in class_subject_pools[current_class].items()
                if subj != current_subject and len(indices) > 0
            }
            if not other_subject_pools:
                continue

            for channel_idx in range(max_channels):
                if not channel_swap_decisions[channel_idx]:
                    continue
                source_subject = random.choice(list(other_subject_pools.keys()))
                source_sample_idx = random.choice(other_subject_pools[source_subject])
                augmented_data[sample_idx, channel_idx, :, :] = temp_channel_data[source_sample_idx, channel_idx, :, :]

        return augmented_data


class ChannelwiseDataAugmentation(torch.nn.Module):
    def __init__(self, augmentation_methods: Union[object, List[object]]):
        super().__init__()

        if not isinstance(augmentation_methods, list):
            augmentation_methods = [augmentation_methods]

        self.augmentation_methods = []
        supported_types = (CorticalRegionChannelSwap, SubjectLevelChannelSwap)

        for i, method in enumerate(augmentation_methods):
            if isinstance(method, supported_types):
                self.augmentation_methods.append(method)
            else:
                raise ValueError(
                    f"Augmentation method at index {i} is of type {type(method).__name__}, "
                    f"but only {[cls.__name__ for cls in supported_types]} are supported."
                )

    def forward(self, data: torch.Tensor, y_labels: torch.Tensor = None, domain_labels: torch.Tensor = None) -> torch.Tensor:
        augmented_data = (data, y_labels, domain_labels)

        for method in self.augmentation_methods:
            result = method(augmented_data)
            augmented_data = (result, y_labels, domain_labels)

        return augmented_data[0]
